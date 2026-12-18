"""Classical baseline: character n-gram TF-IDF + logistic regression, logged to the same experiment.

A neural model has to beat this to be worth its latency.
"""

from __future__ import annotations

import os
import pickle
import time
from pathlib import Path

import mlflow
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from intentlab.data import generate, load_test, split

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    train, val = split(generate())
    test = load_test()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    mlflow.set_experiment("intent-router")
    with mlflow.start_run(run_name="tfidf-logreg"):
        mlflow.log_params({"framework": "scikit-learn", "features": "char_wb 2-5 tfidf", "C": 8.0})
        pipe = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
                             LogisticRegression(C=8.0, max_iter=2000))
        t0 = time.perf_counter()
        pipe.fit([r["text"] for r in train], [r["label"] for r in train])
        mlflow.log_metric("train_seconds", time.perf_counter() - t0)
        pred = pipe.predict([r["text"] for r in test])
        gold = [r["label"] for r in test]
        acc, f1 = accuracy_score(gold, pred), f1_score(gold, pred, average="macro")
        t0 = time.perf_counter()
        for r in test[:50]:
            pipe.predict([r["text"]])
        lat = (time.perf_counter() - t0) / 50 * 1000
        mlflow.log_metrics({"val_acc": pipe.score([r["text"] for r in val], [r["label"] for r in val]),
                            "test_acc": acc, "test_macro_f1": f1, "latency_ms": lat})
        out = ROOT / "models" / "tfidf_logreg.pkl"
        out.parent.mkdir(exist_ok=True)
        out.write_bytes(pickle.dumps(pipe))
        print(f"tfidf: test_acc={acc:.3f} macro_f1={f1:.3f} latency={lat:.1f}ms")


if __name__ == "__main__":
    main()
