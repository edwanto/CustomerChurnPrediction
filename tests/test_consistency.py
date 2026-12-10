"""Согласованность онлайн-хранилища и витрины.

Это тест, ради которого затевался Feature Store. Он отвечает на вопрос:
увидит ли модель в проде то же, что видела при обучении. Проверка идёт
по всем 5074 строкам и всем 37 признакам, а не по выборке: расхождения
встречаются в 1.5% строк, и на сотне их не видно.
"""
from datetime import date, timedelta

import numpy as np
import pytest

from src.feature_store.batch import load_rows, refresh_customer
from src.feature_store.registry import FEATURE_NAMES
from src.feature_store.state import CustomerState, to_features

ANCHOR = date(2024, 1, 1)
TOLERANCE = 1e-6


@pytest.fixture(scope="module")
def store():
    from src.feature_store.store import PostgresOnlineStore

    try:
        return PostgresOnlineStore()
    except Exception as exc:
        pytest.skip(f"Postgres недоступен: {exc}")


@pytest.fixture(scope="module")
def loaded(store, features):
    """Один раз за сессию заливает всю витрину в хранилище."""
    return load_rows(features, store, ANCHOR)


def _mismatches(store, features):
    """Все расхождения между хранилищем и витриной, по признакам."""
    columns = list(FEATURE_NAMES)
    frame = store.load_frame()
    merged = features[["customer_id"] + columns].merge(
        frame, on="customer_id", how="left", suffixes=("_store", "_online"))

    missing = int(merged[f"{columns[0]}_online"].isna().sum())
    problems: list[tuple[str, int, list[int]]] = []
    if missing:
        problems.append(("<строка отсутствует>", missing, []))

    for column in columns:
        expected = merged[f"{column}_store"]
        actual = merged[f"{column}_online"]
        if expected.dtype == bool:
            bad = expected.astype(bool).to_numpy() != actual.astype(bool).to_numpy()
        else:
            diff = np.abs(expected.astype(float).to_numpy()
                          - actual.astype(float).to_numpy())
            bad = np.nan_to_num(diff, nan=np.inf) > TOLERANCE
        if bad.any():
            problems.append((column, int(bad.sum()),
                             merged.loc[bad, "customer_id"].tolist()[:5]))
    return problems


def test_load_covers_all_rows(loaded, features):
    assert loaded.rows == len(features) == 5074
    assert loaded.stored == 5074
    assert loaded.with_state == 5074
    assert loaded.anchor == ANCHOR.isoformat()


def test_store_has_every_customer(store, features, loaded):
    stored = set(int(x) for x in store.load_frame()["customer_id"])
    expected = set(int(x) for x in features["customer_id"])
    assert expected <= stored, f"нет {len(expected - stored)} клиентов"


def test_store_matches_features(store, features, loaded):
    """Витрина и хранилище совпадают по всем 37 признакам на 5074 строках."""
    problems = _mismatches(store, features)
    assert not problems, f"расхождения: {problems[:8]}"


def test_as_of_is_the_anchor(store, loaded):
    from sqlalchemy import text

    with store.engine.begin() as connection:
        distinct = connection.execute(text(
            "select distinct as_of::date from feature_store.online_entity")).all()
    dates = sorted({str(row[0]) for row in distinct})
    assert dates == [ANCHOR.isoformat()], dates


def test_state_survives_json(store, features, loaded):
    """Состояние переживает запись и чтение без потерь."""
    checked = 0
    for _, row in features.head(20).iterrows():
        entity = store.get(int(row["customer_id"]))
        restored = CustomerState.from_dict(entity["state"])
        assert restored.to_dict() == entity["state"]
        assert to_features(restored, ANCHOR) == entity["features"]
        checked += 1
    assert checked == 20


def test_reload_is_stable(store, features, loaded):
    """Повторная загрузка не меняет признаки — только версию."""
    from src.feature_store.store import MemoryOnlineStore

    small = features.head(200)
    memory = MemoryOnlineStore()
    load_rows(small, memory, ANCHOR)
    first = {r["customer_id"]: dict(r["features"])
             for r in memory.iter_states()
             for r in [{"customer_id": r["customer_id"],
                        "features": memory.get(r["customer_id"])["features"]}]}

    load_rows(small, memory, ANCHOR)
    second = {cid: memory.get(cid)["features"] for cid in first}
    assert first == second
    assert all(memory.get(cid)["version"] >= 2 for cid in first)


def test_refresh_ages_feature(store, features, loaded):
    """Пересчёт на новую дату двигает day_since_last_order.

    Ровно этого не умеет витрина: там значение заморожено на момент
    загрузки и одинаково устаревает у всех клиентов.
    """
    from src.feature_store.store import MemoryOnlineStore

    order_rows = features[
        (features["order_count"] > 0) & (~features["order_count_is_null"])]
    assert not order_rows.empty, "нет строк с заказами — проверка невозможна"
    customer_id = int(order_rows.iloc[0]["customer_id"])

    memory = MemoryOnlineStore()
    entity = store.get(customer_id)
    memory.upsert(customer_id, entity["features"], entity["state"], ANCHOR)

    before = memory.get(customer_id)["features"]["day_since_last_order"]
    later = ANCHOR + timedelta(days=30)
    assert refresh_customer(memory, customer_id, later)

    after = memory.get(customer_id)["features"]["day_since_last_order"]
    assert after == before + 30


def test_refresh_at_anchor_is_noop(store, features, loaded):
    """Пересчёт на ту же дату не меняет ни одного признака."""
    from src.feature_store.store import MemoryOnlineStore

    memory = MemoryOnlineStore()
    customer_id = int(features.iloc[0]["customer_id"])
    entity = store.get(customer_id)
    memory.upsert(customer_id, entity["features"], entity["state"], ANCHOR)

    before = dict(memory.get(customer_id)["features"])
    refresh_customer(memory, customer_id, ANCHOR)
    assert memory.get(customer_id)["features"] == before


def test_unknown_customer_returns_false(store, loaded):
    from src.feature_store.store import MemoryOnlineStore

    assert refresh_customer(MemoryOnlineStore(), 10**12, ANCHOR) is False
    