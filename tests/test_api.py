"""Контракт HTTP-сервиса."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.service import THRESHOLD, get_features
import json


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def payload(features):
    """Первый клиент витрины в виде запроса."""
    row = features.iloc[0]
    return {c: float(row[c]) for c in get_features()}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["n_features"] == 37


def test_model_info(client):
    r = client.get("/model/info")
    assert r.status_code == 200
    body = r.json()
    assert body["n_features"] == 37
    assert len(body["features"]) == 37
    # Канон артефакта: 2006 профилей, 367 уходов. Витрина (5074 / 841) —
    # это features.customer_features, на ней артефакт не обучался.
    assert body["trained_on"] == 2006
    assert body["positives"] == 367
    assert body["version"] == "hgb-37-isotonic-v2-grouped"
    assert body["threshold"] == pytest.approx(THRESHOLD)


def test_predict_valid(client, payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["threshold"] == pytest.approx(THRESHOLD)
    assert body["decision"] == (body["churn_probability"] >= THRESHOLD)


def test_predict_deterministic(client, payload):
    a = client.post("/predict", json=payload).json()
    b = client.post("/predict", json=payload).json()
    assert a == b


def test_predict_missing_field(client, payload):
    broken = dict(payload)
    broken.pop(next(iter(broken)))
    r = client.post("/predict", json=broken)
    assert r.status_code == 422


def test_predict_extra_field(client, payload):
    r = client.post("/predict", json={**payload, "unknown_feature": 1.0})
    assert r.status_code == 422


def test_predict_empty(client):
    assert client.post("/predict", json={}).status_code == 422


def test_predict_null_field(client, payload):
    """null вместо числа: схема отвергает, тип не совпадает."""
    broken = {**payload, next(iter(payload)): None}
    r = client.post("/predict", json=broken)
    assert r.status_code == 422


def test_predict_nan_string(client, payload):
    """Строка "NaN" не становится числом."""
    key = next(iter(payload))
    broken = {**payload, key: "NaN"}
    r = client.post("/predict", json=broken)
    assert r.status_code == 422


def test_predict_nan_token(client, payload):
    """Литерал NaN в теле запроса отклоняется.

    Отправить NaN через json= нельзя: httpx сериализует тело с
    allow_nan=False и падает до запроса. Тело собирается вручную.
    """
    key = next(iter(payload))
    body = {k: (float("nan") if k == key else v) for k, v in payload.items()}
    raw = json.dumps(body, allow_nan=True)
    r = client.post("/predict", content=raw,
                    headers={"content-type": "application/json"})
    assert r.status_code == 422, r.text
    detail = r.json()["detail"]
    assert detail[0]["type"] == "finite_number"
    assert detail[0]["loc"] == ["body", key]
    assert detail[0]["input"] == "nan"


def test_batch_matches_single(client, payload):
    single = client.post("/predict", json=payload).json()
    batch = client.post("/predict/batch",
                        json={"customers": [payload, payload]}).json()
    assert batch["n"] == 2
    assert batch["predictions"][0] == single
    assert batch["predictions"][1] == single


def test_batch_empty(client):
    assert client.post("/predict/batch",
                       json={"customers": []}).status_code == 422


def test_batch_too_large(client, payload):
    assert client.post("/predict/batch",
                       json={"customers": [payload] * 1001}).status_code == 422


BATCH_LIMIT = 1000


def test_decision_spread(client, features):
    """На всей витрине решение принимается не всегда и не никогда.

    Лимит одного запроса 1000, поэтому база прогоняется частями —
    именно так и должна работать пакетная оценка витрины. Охват
    проверяется не на «хоть один сработал», а в полосе вокруг
    ожидаемых 17.4% из блока 3.
    """
    cols = list(get_features())
    rows = features[cols].to_numpy()
    decided = 0

    for start in range(0, len(rows), BATCH_LIMIT):
        chunk = [{c: float(v) for c, v in zip(cols, r)}
                 for r in rows[start:start + BATCH_LIMIT]]
        r = client.post("/predict/batch", json={"customers": chunk})
        assert r.status_code == 200, r.text
        decided += sum(p["decision"] for p in r.json()["predictions"])

    total = len(rows)
    share = decided / total
    assert 0 < decided < total
    assert 0.10 < share < 0.30, (
        f"порог {THRESHOLD} дал охват {share:.3f} на {total} строках")
    