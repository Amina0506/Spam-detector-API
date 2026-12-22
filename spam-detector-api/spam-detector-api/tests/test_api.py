import os
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import main  # noqa: E402


@pytest.fixture()
def client():
    main.limiter.reset()
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_spam_detected(client):
    r = client.post("/predict", json={"text": "WINNER! Claim your free prize now, click the link"})
    assert r.status_code == 200
    assert r.json()["is_spam"] is True


def test_ham_detected(client):
    r = client.post("/predict", json={"text": "Can you send me the lecture notes before the exam?"})
    assert r.status_code == 200
    assert r.json()["is_spam"] is False


def test_empty_text_rejected(client):
    assert client.post("/predict", json={"text": ""}).status_code == 422


def test_too_long_text_rejected(client):
    assert client.post("/predict", json={"text": "a" * 1001}).status_code == 422


def test_missing_field_rejected(client):
    assert client.post("/predict", json={}).status_code == 422


def test_batch(client):
    r = client.post("/predict/batch", json={"messages": [{"text": "Free prize, click here now"}, {"text": "See you at lunch tomorrow"}]})
    assert r.status_code == 200
    assert len(r.json()) == 2


def test_batch_too_large_rejected(client):
    r = client.post("/predict/batch", json={"messages": [{"text": "hi"}] * 21})
    assert r.status_code == 422


def test_rate_limit(client):
    codes = [client.post("/predict", json={"text": "hello there"}).status_code for _ in range(12)]
    assert 429 in codes


def test_api_key_required_when_set(client, monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "secret")
    assert client.post("/predict", json={"text": "hello"}).status_code == 401
    ok = client.post("/predict", json={"text": "hello"}, headers={"X-API-Key": "secret"})
    assert ok.status_code == 200

def test_web_interface_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "Spam Detector" in r.text
 
 
def test_root_accepts_head(client):
    assert client.head("/").status_code == 200
 
 
def test_api_info(client):
    r = client.get("/api")
    assert r.status_code == 200
    assert r.json()["name"] == "Spam Detector API"
