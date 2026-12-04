import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import torch


def tokenize(sentence):
    return re.findall(r"\w+|[^\w\s]", unicodedata.normalize("NFC", sentence).lower())


class Vocab:
    pad_idx, bos_idx, eos_idx, unk_idx = range(4)

    def __init__(self, train_path, max_words=8000):
        rows = json.loads(Path(train_path).read_text(encoding="utf-8"))
        self.words = {}
        self.ids = {}
        for language in ("english", "vietnamese"):
            counts = Counter(word for row in rows for word in tokenize(row[language]))
            self.words[language] = ["<pad>", "<bos>", "<eos>", "<unk>"] + [word for word, _ in counts.most_common(max_words - 4)]
            self.ids[language] = {word: index for index, word in enumerate(self.words[language])}

    def encode_sentence(self, sentence, language):
        ids = self.ids[language]
        tokens = [ids.get(word, self.unk_idx) for word in tokenize(sentence)]
        return torch.tensor([self.bos_idx, *tokens, self.eos_idx], dtype=torch.long)

    def decode_sentence(self, tokens, language):
        words = self.words[language]
        sentence = []
        for token in tokens:
            if token == self.eos_idx:
                break
            if token not in (self.pad_idx, self.bos_idx):
                sentence.append(words[token])
        return " ".join(sentence)
