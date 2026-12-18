"""The same intent classifier in PyTorch, logged to the same MLflow experiment for comparison.

    python -m intentlab.train_torch --epochs 12
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import mlflow
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from intentlab.data import INTENTS, generate, load_test, split

ROOT = Path(__file__).resolve().parent.parent
SEQ_LEN = 24


class Vocab:
    def __init__(self, texts: list[str], max_tokens: int = 4000):
        counts = Counter(w for t in texts for w in self.tokenize(t))
        self.itos = ["<pad>", "<unk>"] + [w for w, _ in counts.most_common(max_tokens - 2)]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def encode(self, text: str) -> list[int]:
        ids = [self.stoi.get(w, 1) for w in self.tokenize(text)][:SEQ_LEN]
        return ids + [0] * (SEQ_LEN - len(ids))


class BiGRUClassifier(nn.Module):
    def __init__(self, vocab_size: int, emb: int = 64, units: int = 48, dropout: float = 0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.gru = nn.GRU(emb, units, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(units * 2, len(INTENTS))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        lengths = (ids != 0).sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(self.emb(ids), lengths, batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        return self.out(self.drop(torch.cat([h[0], h[1]], dim=1)))


def tensors(rows: list[dict], vocab: Vocab) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.tensor([vocab.encode(r["text"]) for r in rows])
    y = torch.tensor([INTENTS.index(r["label"]) for r in rows])
    return x, y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--units", type=int, default=48)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    train, val = split(generate(seed=args.seed))
    test = load_test()
    vocab = Vocab([r["text"] for r in train])
    xtr, ytr = tensors(train, vocab)
    xva, yva = tensors(val, vocab)
    xte, yte = tensors(test, vocab)

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    mlflow.set_experiment("intent-router")
    with mlflow.start_run(run_name="torch-bigru"):
        mlflow.log_params({"framework": "pytorch", **vars(args), "train_rows": len(train)})
        model = BiGRUClassifier(len(vocab.itos), args.emb, args.units, args.dropout)
        opt = torch.optim.Adam(model.parameters(), lr=2e-3)
        loss_fn = nn.CrossEntropyLoss()
        best, best_state, bad = 0.0, None, 0
        t0 = time.perf_counter()
        for epoch in range(args.epochs):
            model.train()
            perm = torch.randperm(len(xtr))
            for i in range(0, len(perm), 64):
                idx = perm[i:i + 64]
                opt.zero_grad()
                loss = loss_fn(model(xtr[idx]), ytr[idx])
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                val_acc = (model(xva).argmax(1) == yva).float().mean().item()
            mlflow.log_metrics({"val_acc": val_acc, "train_loss": loss.item()}, step=epoch)
            print(f"epoch {epoch + 1}: val_acc={val_acc:.3f}")
            if val_acc > best:
                best, best_state, bad = val_acc, {k: v.clone() for k, v in model.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 3:
                    break
        mlflow.log_metric("train_seconds", time.perf_counter() - t0)
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            pred = model(xte).argmax(1)
            acc = accuracy_score(yte, pred)
            f1 = f1_score(yte, pred, average="macro")
            t0 = time.perf_counter()
            for i in range(50):
                model(xte[i % len(xte)].unsqueeze(0))
            p50_ms = (time.perf_counter() - t0) / 50 * 1000
        mlflow.log_metrics({"test_acc": acc, "test_macro_f1": f1, "latency_ms": p50_ms})

        out = ROOT / "models"
        out.mkdir(exist_ok=True)
        torch.save(model.state_dict(), out / "torch_intent.pt")
        (out / "torch_vocab.json").write_text(json.dumps(vocab.itos))
        mlflow.log_artifact(str(out / "torch_intent.pt"))
        print(f"torch: test_acc={acc:.3f} macro_f1={f1:.3f} latency={p50_ms:.1f}ms")


if __name__ == "__main__":
    main()
