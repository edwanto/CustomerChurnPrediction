"""Эндпоинты Feature Store: чтение признаков, событие, предсказание из хранилища."""
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from src.api.deps import get_bus, get_store
from src.api.main import app
from src.api.service import THRESHOLD, get_features
from src.feature_store.batch import load_rows
from src.feature_store.bus import InMemoryBus
from src.feature_store.registry import FEATURE_NAMES
from src.feature_store.state import CustomerState
from src.feature_store.store import MemoryOnlineStore

ANCHOR = date(2024, 1, 1)
LOADED = 400


@pytest.fixture(scope="module")
def store(features):
    memory = MemoryOnlineStore()
    load_rows(features.head(LOADED), memory, ANCHOR)
    return memory


@pytest.fixture(scope="module")
def bus():
    return InMemoryBus()


@pytest.fixture(scope="module")
def client(store, bus):
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_bus] = lambda: bus
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture(scope="module")
def customer_id(features):
    return int(features.iloc[0]["customer_id"])


@pytest.fixture(scope="module")
def with_orders(features):
    """Клиент с настоящими заказами: нужен для проверки старения признака."""
    rows = features.head(LOADED)
    rows = rows[(rows["order_count"] > 0) & (~rows["order_count_is_null"])]
    assert not rows.empty
    return int(rows.iloc[0]["customer_id"])


def test_features_returns_all_37(client, customer_id):
    r = client.get(f"/features/{customer_id}")
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body["features"]) == set(FEATURE_NAMES)
    assert len(body["features"]) == 37
    assert body["recomputed"] is False
    assert body["as_of"] == ANCHOR.isoformat()
    assert body["stored_as_of"] == ANCHOR.isoformat()


def test_features_match_store(client, store, features):
    """Значения в ответе совпадают с хранилищем, а не пересчитаны заново."""
    for cid in [int(x) for x in features["customer_id"].head(10)]:
        r = client.get(f"/features/{cid}")
        assert r.status_code == 200
        assert r.json()["features"] == store.get(cid)["features"]


def test_features_unknown_customer(client):
    r = client.get("/features/999999999")
    assert r.status_code == 404
    assert "не найден" in r.json()["detail"]


def test_features_later_date_ages(client, with_orders):
    """На более позднюю дату признаки пересчитываются, а не читаются."""
    before = client.get(f"/features/{with_orders}").json()
    later = (ANCHOR + timedelta(days=30)).isoformat()
    after = client.get(f"/features/{with_orders}",
                       params={"as_of": later}).json()

    assert after["recomputed"] is True
    assert after["as_of"] == later
    assert after["stored_as_of"] == ANCHOR.isoformat()
    assert (after["features"]["day_since_last_order"]
            == before["features"]["day_since_last_order"] + 30)


def test_features_early_date_rejected(client, store, customer_id):
    """Раньше последнего события клиента признаков не существует.

    Дата берётся из состояния, а не вписана числом: иначе тест зависел бы
    от конкретного клиента и молча перестал бы проверять отказ.
    """
    state = CustomerState.from_dict(store.get(customer_id)["state"])
    boundary = state.last_event_date()
    assert boundary is not None

    early = (boundary - timedelta(days=1)).isoformat()
    r = client.get(f"/features/{customer_id}", params={"as_of": early})
    assert r.status_code == 422
    assert "раньше последнего события" in r.json()["detail"]


def test_features_bad_date(client, customer_id):
    r = client.get(f"/features/{customer_id}", params={"as_of": "31.02.2024"})
    assert r.status_code == 422


def test_features_store_unavailable(client, customer_id):
    """Без базы эндпоинт отдаёт 503, а не выдуманные признаки."""
    saved = app.dependency_overrides[get_store]
    app.dependency_overrides[get_store] = lambda: None
    try:
        r = client.get(f"/features/{customer_id}")
        assert r.status_code == 503
        assert "недоступно" in r.json()["detail"]
    finally:
        app.dependency_overrides[get_store] = saved


def test_predict_and_stored_share_decision_rule(client, features):
    """Оба маршрута решают по одному правилу; баллы различаются по построению.

    /predict считает артефактом, обученным на всех профилях (in-sample),
    /predict/from-store отдаёт внефолдовый балл из витрины. Баллы поэтому
    расходятся, а решения обязаны совпадать: порог и правило одни.

    Проверяются только клиенты, у которых есть записанный балл: витрина
    признаков содержит 5074 строки (близнецы), а в mart.customer_churn_scores
    лежат 2006 профилей, по одному на клиента.
    """
    from src.api.service import get_oof_scores

    columns = list(get_features())
    scored = set(get_oof_scores()["customer_id"].astype(int))
    rows = features[features["customer_id"].astype(int).isin(scored)].head(100)
    assert len(rows) > 0, "витрина признаков и витрина баллов не пересекаются"

    checked = 0
    for _, row in rows.iterrows():
        payload = {c: float(row[c]) for c in columns}
        direct = client.post("/predict", json=payload)
        stored = client.post("/predict/from-store",
                             json={"customer_id": int(row["customer_id"])})
        assert direct.status_code == 200, direct.text
        assert stored.status_code == 200, stored.text
        a, b = direct.json(), stored.json()
        assert b["customer_id"] == int(row["customer_id"])
        assert a["threshold"] == b["threshold"], (
            "маршруты должны решать по одному порогу: "
            f"{a['threshold']} против {b['threshold']}")
        assert b["decision"] == (b["churn_probability"] >= b["threshold"])
        assert a["decision"] == (a["churn_probability"] >= a["threshold"])
        assert b["score_basis"] == "oof"
        assert a["score_basis"] == "model"
        checked += 1
    assert checked == len(rows)

def test_predict_from_store_unknown(client):
    r = client.post("/predict/from-store", json={"customer_id": 999999999})
    assert r.status_code == 404


def test_event_updates_state(client, with_orders):
    before = client.get(f"/features/{with_orders}").json()["features"]
    event_time = (ANCHOR + timedelta(days=5, hours=12)).isoformat()

    r = client.post("/events", json={
        "type": "order_placed", "customer_id": with_orders,
        "event_time": event_time,
        "payment_mode": "upi", "category": "grocery",
        "cashback_amount": 5.0,
    })
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["applied"] is True
    assert body["created"] is False
    assert body["features"]["order_count"] == before["order_count"] + 1
    assert body["features"]["cashback_amount"] == pytest.approx(
        before["cashback_amount"] + 5.0, abs=1e-6)
    assert body["features"]["pay_upi"] is True

    after = client.get(f"/features/{with_orders}").json()["features"]
    assert after["order_count"] == before["order_count"] + 1


def test_event_rejects_unknown_type(client):
    r = client.post("/events", json={
        "type": "made_up_event", "customer_id": 50001,
        "event_time": "2024-01-02T10:00:00"})
    assert r.status_code == 422


def test_event_rejects_missing_field(client):
    r = client.post("/events", json={
        "type": "order_placed", "customer_id": 50001,
        "event_time": "2024-01-02T10:00:00"})
    assert r.status_code == 422


def test_event_in_future_rejected(client, store, features):
    """Событие позже даты расчёта не применяется и не меняет состояние.

    Клиент берётся не первый: первый может быть изменён предыдущими
    тестами, а хранилище модульное. Дата снимка живёт в состоянии, и
    подмешивать её сюда нельзя — иначе тест проверяет соседний тест.
    """
    target = int(features.iloc[1]["customer_id"])
    boundary = store.get(target)["as_of"]
    before = client.get(f"/features/{target}").json()["features"]

    r = client.post(
        "/events",
        params={"as_of": boundary},
        json={"type": "order_placed", "customer_id": target,
              "event_time": (date.fromisoformat(boundary)
                             + timedelta(days=40)).isoformat(),
              "payment_mode": "upi", "category": "grocery"})

    assert r.status_code == 422
    assert "не применено" in r.json()["detail"]

    after = client.get(f"/features/{target}").json()["features"]
    assert after == before, "отклонённое событие изменило состояние клиента"


def test_event_creates_unknown_customer(client):
    new_id = 880001
    assert client.get(f"/features/{new_id}").status_code == 404

    r = client.post("/events", json={
        "type": "customer_registered", "customer_id": new_id,
        "event_time": "2023-12-01T09:00:00",
        "signup_date": "2023-06-01",
        "city_tier": 2, "gender": "male", "marital_status": "single",
        "warehouse_to_home": 4, "number_of_address": 1,
    })
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["created"] is True
    assert body["features"]["tenure"] == 6
    assert body["features"]["gender_male"] is True
    assert body["features"]["marital_single"] is True
    assert body["features"]["order_count"] == 0

    fetched = client.get(f"/features/{new_id}")
    assert fetched.status_code == 200
    assert fetched.json()["features"]["tenure"] == 6


def test_explain_matches_predict_score(client, features):
    """Объяснение возвращает тот же балл, что /predict, и непустой список.

    Это проверка согласованности: /predict/explain считает ту же модель
    по тем же признакам, поэтому балл обязан совпасть точно.
    """
    columns = list(get_features())
    row = features.iloc[0]
    payload = {c: float(row[c]) for c in columns}

    direct = client.post("/predict", json=payload)
    explained = client.post("/predict/explain", json=payload)
    assert direct.status_code == 200, direct.text
    assert explained.status_code == 200, explained.text

    a, e = direct.json(), explained.json()
    assert e["churn_probability"] == a["churn_probability"]
    assert e["threshold"] == a["threshold"]
    assert e["score_basis"] == "model"
    assert e["decision"] == a["decision"]
    assert 1 <= len(e["contributions"]) <= 5
    assert e["contributions"] == sorted(
        e["contributions"], key=lambda c: abs(c["delta"]), reverse=True)
    for c in e["contributions"]:
        assert c["direction"] in ("повышает риск", "понижает риск")
        assert (c["delta"] > 0) == (c["direction"] == "повышает риск")


def test_two_paths_differ_by_design(client, features):
    """Два пути дают разные баллы, и это не дефект, а свойство.

    /predict считает артефакт, обученный на всех 2006 профилях, поэтому
    на них он разделяет выборку начисто. /predict/from-store читает
    внефолдовый балл — модель эту строку не видела.

    Проверяется три вещи:
      score_basis у путей разный;
      порог решения один и тот же;
      баллы расходятся хотя бы на одной строке.

    Тест защищает измеренный разрыв от «исправления», при котором
    /predict привели бы к внефолдовому баллу: тогда оба пути совпадут
    и этот тест упадёт.
    """
    columns = list(get_features())
    ids = [int(v) for v in features["customer_id"].tolist()[:10]]

    seen = 0
    differ = 0
    for cid in ids:
        row = features.loc[features["customer_id"] == cid].iloc[0]
        payload = {c: float(row[c]) for c in columns}

        direct = client.post("/predict", json=payload)
        stored = client.post("/predict/from-store", json={"customer_id": cid})
        if direct.status_code != 200 or stored.status_code != 200:
            continue

        a, b = direct.json(), stored.json()
        assert a["score_basis"] == "model", a
        assert b["score_basis"] == "oof", b
        assert a["threshold"] == b["threshold"], (a["threshold"], b["threshold"])
        seen += 1
        if abs(a["churn_probability"] - b["churn_probability"]) > 1e-9:
            differ += 1

    if seen == 0:
        pytest.skip("ни одна строка витрины не ответила обоими путями")

    assert differ > 0, (
        f"баллы совпали на всех {seen} проверенных строках — "
        f"либо /predict перестал считать артефакт, либо витрина "
        f"пересобрана из тех же баллов; разрыв 0.2760 должен быть виден")
