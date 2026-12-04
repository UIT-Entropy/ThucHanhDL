import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class Seq2Seq(nn.Module):
    def __init__(self, vocab, attention, hidden_size=256):
        super().__init__()
        self.vocab = vocab
        self.attention = attention
        bidirectional = attention == "bahdanau"
        memory_size = hidden_size * (2 if bidirectional else 1)
        self.source_embedding = nn.Embedding(len(vocab.words["english"]), hidden_size, padding_idx=0)
        self.target_embedding = nn.Embedding(len(vocab.words["vietnamese"]), hidden_size, padding_idx=0)
        self.encoder = nn.LSTM(hidden_size, hidden_size, 3, batch_first=True, dropout=0.1, bidirectional=bidirectional)
        self.decoder = nn.LSTM(hidden_size + (memory_size if bidirectional else 0), hidden_size, 3, batch_first=True, dropout=0.1)
        if bidirectional:
            self.hidden_bridge = nn.Linear(memory_size, hidden_size)
            self.cell_bridge = nn.Linear(memory_size, hidden_size)
            self.key = nn.Linear(memory_size, hidden_size, bias=False)
            self.query = nn.Linear(hidden_size, hidden_size, bias=False)
            self.energy = nn.Linear(hidden_size, 1, bias=False)
            self.readout = nn.Linear(hidden_size * 2 + memory_size, hidden_size * 2)
        if attention == "luong":
            self.key = nn.Linear(hidden_size, hidden_size, bias=False)
            self.combine = nn.Linear(hidden_size * 2, hidden_size)
        self.output = nn.Linear(hidden_size, len(vocab.words["vietnamese"]))

    def encode(self, source, lengths):
        mask = source.ne(self.vocab.pad_idx)
        packed = pack_padded_sequence(self.source_embedding(source), lengths, batch_first=True, enforce_sorted=False)
        packed, state = self.encoder(packed)
        memory, _ = pad_packed_sequence(packed, batch_first=True, total_length=source.size(1))
        if self.attention == "bahdanau":
            hidden, cell = (value.reshape(3, 2, len(source), -1).transpose(1, 2).flatten(2) for value in state)
            state = self.hidden_bridge(hidden).tanh(), self.cell_bridge(cell).tanh()
        keys = self.key(memory) if self.attention else None
        return memory, keys, mask, state

    def decode(self, embeddings, memory, keys, mask, state):
        if self.attention == "bahdanau":
            scores = self.energy(torch.tanh(keys + self.query(state[0][-1]).unsqueeze(1))).transpose(1, 2)
            context = self.context(scores, memory, mask)
            decoder_input = torch.cat((embeddings, context), dim=-1)
        else:
            decoder_input = embeddings
        features, state = self.decoder(decoder_input, state)
        if self.attention == "bahdanau":
            readout = self.readout(torch.cat((features, embeddings, context), dim=-1))
            features = readout.unflatten(-1, (-1, 2)).amax(dim=-1)
        if self.attention == "luong":
            scores = features @ keys.transpose(1, 2)
            context = self.context(scores, memory, mask)
            features = torch.tanh(self.combine(torch.cat((features, context), dim=-1)))
        return features, state

    @staticmethod
    def context(scores, memory, mask):
        weights = scores.masked_fill(~mask.unsqueeze(1), float("-inf")).softmax(dim=-1)
        return weights @ memory

    def forward(self, source, lengths, target):
        memory, keys, mask, state = self.encode(source, lengths)
        embeddings = self.target_embedding(target[:, :-1])
        if self.attention == "bahdanau":
            steps = []
            for embedding in embeddings.split(1, dim=1):
                features, state = self.decode(embedding, memory, keys, mask, state)
                steps.append(features)
            features = torch.cat(steps, dim=1)
        else:
            features, _ = self.decode(embeddings, memory, keys, mask, state)
        return features

    @torch.no_grad()
    def predict(self, source, lengths, max_steps=100):
        memory, keys, mask, state = self.encode(source, lengths)
        token = source.new_full((len(source), 1), self.vocab.bos_idx)
        finished = torch.zeros_like(token, dtype=torch.bool)
        tokens = []
        for _ in range(max_steps):
            features, state = self.decode(self.target_embedding(token), memory, keys, mask, state)
            logits = self.output(features)
            logits[..., :self.vocab.eos_idx] = float("-inf")
            token = logits.argmax(dim=-1).masked_fill(finished, self.vocab.eos_idx)
            tokens.append(token)
            finished |= token.eq(self.vocab.eos_idx)
            if finished.all():
                break
        return torch.cat(tokens, dim=1)
