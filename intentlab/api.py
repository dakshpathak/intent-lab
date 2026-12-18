"""FastAPI service that routes a caller's utterance to an intent.

    INTENT_BACKEND=torch uvicorn intentlab.api:app --port 8080

Backends: tfidf (default, no deep-learning deps at runtime), torch, keras.
Low-confidence predictions are returned as `handoff` so the voice agent can pass the call to staff
instead of acting on a guess.
"""

from __future__ import annotations

import json
import os
import pickle
import time
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from intentlab.data import INTENTS

MODELS = Path(os.environ.get("INTENT_MODEL_DIR", Path(__file__).resolve().parent.parent / "models"))
THRESHOLD = float(os.environ.get("INTENT_MIN_CONFIDENCE", "0.55"))


class Backend(Protocol):
    name: str

    def probs(self, text: str) -> list[float]: ...


class TfidfBackend:
    name = "tfidf"

    def __init__(self) -> None:
        self.pipe = pickle.loads((MODELS / "tfidf_logreg.pkl").read_bytes())
        self.order = [list(self.pipe.classes_).index(i) for i in INTENTS]

    def probs(self, text: str) -> list[float]:
        p = self.pipe.predict_proba([text])[0]
        return [float(p[i]) for i in self.order]


class TorchBackend:
    name = "torch"

    def __init__(self) -> None:
        import torch

        from intentlab.train_torch import BiGRUClassifier, Vocab

        itos = json.loads((MODELS / "torch_vocab.json").read_text())
        self.vocab = Vocab.__new__(Vocab)
        self.vocab.itos, self.vocab.stoi = itos, {w: i for i, w in enumerate(itos)}
        self.model = BiGRUClassifier(len(itos))
        self.model.load_state_dict(torch.load(MODELS / "torch_intent.pt", weights_only=True))
        self.model.eval()
        self.torch = torch

    def probs(self, text: str) -> list[float]:
        with self.torch.no_grad():
            logits = self.model(self.torch.tensor([self.vocab.encode(text)]))
        return self.torch.softmax(logits, 1)[0].tolist()


class KerasBackend:
    name = "keras"

    def __init__(self) -> None:
        import tensorflow as tf

        model = tf.keras.models.load_model(MODELS / "keras_intent.keras")
        self.fn = tf.function(lambda x: model(x, training=False))
        self.tf = tf

    def probs(self, text: str) -> list[float]:
        return self.fn(self.tf.constant([text]))[0].numpy().tolist()


BACKENDS = {"tfidf": TfidfBackend, "torch": TorchBackend, "keras": KerasBackend}


@lru_cache(maxsize=1)
def backend() -> Backend:
    name = os.environ.get("INTENT_BACKEND", "tfidf")
    if name not in BACKENDS:
        raise RuntimeError(f"unknown INTENT_BACKEND {name!r}; choose from {sorted(BACKENDS)}")
    return BACKENDS[name]()


class PredictIn(BaseModel):
    text: str = Field(min_length=1, max_length=500)


class PredictOut(BaseModel):
    intent: str
    confidence: float
    action: str  # "route" or "handoff"
    scores: dict[str, float]
    backend: str
    latency_ms: float


app = FastAPI(title="intent-lab", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "backend": backend().name}


@app.post("/predict", response_model=PredictOut)
def predict(body: PredictIn) -> PredictOut:
    text = " ".join(body.text.lower().split())
    if not text:
        raise HTTPException(422, "text is empty after normalisation")
    t0 = time.perf_counter()
    b = backend()
    probs = b.probs(text)
    latency = (time.perf_counter() - t0) * 1000
    best = max(range(len(INTENTS)), key=probs.__getitem__)
    intent, conf = INTENTS[best], probs[best]
    if intent == "talk_to_human" or conf < THRESHOLD:
        action = "handoff"
    else:
        action = "route"
    return PredictOut(intent=intent, confidence=round(conf, 4), action=action,
                      scores={k: round(v, 4) for k, v in zip(INTENTS, probs, strict=True)},
                      backend=b.name, latency_ms=round(latency, 2))
