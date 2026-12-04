import torch
from torch import nn

from .metrics import rouge_l


def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss, total_tokens = 0.0, 0
    for source, target, _, _ in loader:
        lengths = source.ne(0).sum(dim=1)
        count = int(target[:, 1:].ne(0).sum())
        source, target = source.to(device), target.to(device)
        optimizer.zero_grad(set_to_none=True)
        features = model(source, lengths, target)
        labels = target[:, 1:]
        valid = labels.ne(0)
        loss = nn.functional.cross_entropy(model.output(features[valid]), labels[valid])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        total_loss += loss.item() * count
        total_tokens += count
    return total_loss / total_tokens


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_score = 0.0
    examples = []
    for source, _, sources, references in loader:
        lengths = source.ne(0).sum(dim=1)
        translations = model.predict(source.to(device), lengths).tolist()
        for english, reference, tokens in zip(sources, references, translations):
            prediction = model.vocab.decode_sentence(tokens, "vietnamese")
            total_score += rouge_l(reference, prediction)
            if len(examples) < 3:
                examples.append({"english": english, "reference": reference, "prediction": prediction})
    return total_score / len(loader.dataset), examples
