import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import LengthBatches, PhoMTDataset, collate_fn
from metrics import rouge_l
from models import Seq2Seq
from vocab import Vocab


ROOT = Path(__file__).resolve().parent
ATTENTION = {1: None, 2: "bahdanau", 3: "luong"}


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


def run_assignment(assignment, epochs=5, batch_size=32, data_dir=ROOT / "data/small-PhoMT", output_dir=None):
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(data_dir)
    output_dir = Path(output_dir) if output_dir else ROOT / "outputs" / f"bai{assignment}"
    output_dir.mkdir(parents=True, exist_ok=True)
    vocab = Vocab(data_dir / "small-train.json")
    datasets = [PhoMTDataset(data_dir / f"small-{split}.json", vocab) for split in ("train", "dev", "test")]
    train = DataLoader(datasets[0], batch_sampler=LengthBatches(datasets[0], batch_size), collate_fn=collate_fn)
    dev, test = [DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn) for dataset in datasets[1:]]
    print(f"{device} | train/dev/test: {[len(dataset) for dataset in datasets]}", flush=True)
    model = Seq2Seq(vocab, ATTENTION[assignment]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_score = -1.0
    history = []
    checkpoint = output_dir / "best_model.pt"
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, train, optimizer, device)
        score, _ = evaluate(model, dev, device)
        history.append({"epoch": epoch, "train_loss": loss, "dev_rouge_l": score})
        print(f"Epoch {epoch}/{epochs} | loss: {loss:.4f} | dev ROUGE-L: {score:.4f}", flush=True)
        if score > best_score:
            best_score, best_epoch = score, epoch
            torch.save(model.state_dict(), checkpoint)
        (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    test_score, examples = evaluate(model, test, device)
    print(f"Best epoch: {best_epoch} | test ROUGE-L: {test_score:.4f}", flush=True)
    result = {"history": history, "best_epoch": best_epoch, "test_rouge_l": test_score, "examples": examples}
    (output_dir / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "vocab.json").write_text(json.dumps(vocab.words, ensure_ascii=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--assignment", type=int, choices=ATTENTION, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    run_assignment(args.assignment, args.epochs, args.batch_size)
