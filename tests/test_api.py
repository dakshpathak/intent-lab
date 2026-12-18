import pytest
from fastapi.testclient import TestClient

from intentlab import api
from intentlab.data import INTENTS


@pytest.fixture(params=["tfidf", "torch"])
def client(request, monkeypatch):
    monkeypatch.setenv("INTENT_BACKEND", request.param)
    api.backend.cache_clear()
    yield TestClient(api.app)
    api.backend.cache_clear()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


@pytest.mark.parametrize("text,intent", [
    ("i want to book an appointment with the dentist tomorrow", "book_appointment"),
    ("please cancel my booking for friday", "cancel_appointment"),
    ("how much does a blood test cost", "price_question"),
])
def test_predicts_clear_cases(client, text, intent):
    r = client.post("/predict", json={"text": text})
    assert r.status_code == 200
    body = r.json()
    assert body["intent"] == intent
    assert set(body["scores"]) == set(INTENTS)
    assert abs(sum(body["scores"].values()) - 1) < 1e-2


def test_human_request_is_handed_off(client):
    body = client.post("/predict", json={"text": "let me talk to a real person"}).json()
    assert body["intent"] == "talk_to_human" and body["action"] == "handoff"


def test_low_confidence_is_handed_off(client, monkeypatch):
    monkeypatch.setattr(api, "THRESHOLD", 1.01)
    body = client.post("/predict", json={"text": "book an appointment"}).json()
    assert body["action"] == "handoff"


def test_rejects_empty_text(client):
    assert client.post("/predict", json={"text": ""}).status_code == 422
    assert client.post("/predict", json={"text": "   "}).status_code == 422
