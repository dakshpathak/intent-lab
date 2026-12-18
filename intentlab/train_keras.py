"""Train the intent classifier with TensorFlow/Keras and log the run to MLflow.

    python -m intentlab.train_keras --epochs 12
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import mlflow
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

from intentlab.data import INTENTS, generate, load_test, split

ROOT = Path(__file__).resolve().parent.parent
MAX_TOKENS, SEQ_LEN = 4000, 24


def build_model(vectorizer: tf.keras.layers.TextVectorization, emb: int = 64, units: int = 48,
                dropout: float = 0.3) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(), dtype=tf.string, name="text")
    x = vectorizer(inputs)
    x = tf.keras.layers.Embedding(MAX_TOKENS, emb, mask_zero=True)(x)
    x = tf.keras.layers.Bidirectional(tf.keras.layers.GRU(units))(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(len(INTENTS), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(2e-3), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def to_xy(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    x = tf.constant([r["text"] for r in rows])
    y = np.array([INTENTS.index(r["label"]) for r in rows])
    return x, y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--units", type=int, default=48)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    train, val = split(generate(seed=args.seed))
    test = load_test()
    xtr, ytr = to_xy(train)
    xva, yva = to_xy(val)
    xte, yte = to_xy(test)

    vec = tf.keras.layers.TextVectorization(max_tokens=MAX_TOKENS, output_sequence_length=SEQ_LEN)
    vec.adapt(xtr)

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    mlflow.set_experiment("intent-router")
    with mlflow.start_run(run_name="keras-bigru"):
        mlflow.log_params({"framework": "tensorflow-keras", **vars(args), "train_rows": len(train)})
        model = build_model(vec, args.emb, args.units, args.dropout)
        t0 = time.perf_counter()
        hist = model.fit(xtr, ytr, validation_data=(xva, yva), epochs=args.epochs, batch_size=64,
                         verbose=2, callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
        mlflow.log_metric("train_seconds", time.perf_counter() - t0)
        for i, (a, va) in enumerate(zip(hist.history["accuracy"], hist.history["val_accuracy"], strict=True)):
            mlflow.log_metrics({"train_acc": a, "val_acc": va}, step=i)

        pred = model.predict(xte, verbose=0).argmax(1)
        acc, f1 = accuracy_score(yte, pred), f1_score(yte, pred, average="macro")
        # Single-utterance latency, which is what a live call sees.
        serve = tf.function(lambda x: model(x, training=False))
        serve(tf.reshape(xte[0], [1]))  # trace once
        t0 = time.perf_counter()
        for i in range(50):
            serve(tf.reshape(xte[i % len(test)], [1]))
        p50_ms = (time.perf_counter() - t0) / 50 * 1000
        mlflow.log_metrics({"test_acc": acc, "test_macro_f1": f1, "latency_ms": p50_ms})

        out = ROOT / "models" / "keras_intent.keras"
        out.parent.mkdir(exist_ok=True)
        model.save(out)
        mlflow.log_artifact(str(out))
        print(f"keras: test_acc={acc:.3f} macro_f1={f1:.3f} latency={p50_ms:.1f}ms saved={out}")


if __name__ == "__main__":
    main()
