import json
from pathlib import Path

from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


class PhoMTDataset(Dataset):
    def __init__(self, path, vocab):
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
        self.items = [(vocab.encode_sentence(row["english"], "english"), vocab.encode_sentence(row["vietnamese"], "vietnamese"), row["english"], row["vietnamese"]) for row in rows]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def collate_fn(items):
    english, vietnamese, sources, references = zip(*items)
    return pad_sequence(english, batch_first=True), pad_sequence(vietnamese, batch_first=True), sources, references


class LengthBatches:
    def __init__(self, dataset, batch_size):
        self.lengths = [max(len(source), len(target)) for source, target, _, _ in dataset.items]
        self.batch_size = batch_size

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        import torch

        order = torch.randperm(len(self.lengths)).tolist()
        pool_size = self.batch_size * 16
        batches = []
        for start in range(0, len(order), pool_size):
            pool = sorted(order[start:start + pool_size], key=self.lengths.__getitem__)
            batches.extend(pool[i:i + self.batch_size] for i in range(0, len(pool), self.batch_size))
        for index in torch.randperm(len(batches)).tolist():
            yield batches[index]
