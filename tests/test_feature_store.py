"""Реестр, агрегация, реконструкция потока, онлайн-хранилище."""
from datetime import date

import pytest

from src.feature_store.registry import (
    FEATURE_NAMES, DEVICE_COLUMNS, MARITAL_COLUMNS, PAYMENT_COLUMNS,
    CATEGORY_COLUMNS, GENDER_COLUMNS, TENURE_NEW_THRESHOLD,
    TENURE_LOYAL_THRESHOLD,
)
from src.feature_store.replay import events_from_row, replay_row
from src.feature_store.state import (
    CustomerState, apply_event, minus_months, months_between, to_features,
)

ANCHOR = date(2024, 1, 1)


def test_registry_size():
    assert len(FEATURE_NAMES) == 37


def test_registry_matches_store(features):
    store_columns = [c for c in features.columns
                     if c not in ("customer_id", "load_id")]
    assert list(FEATURE_NAMES) == store_columns


def test_months_roundtrip():
    for months in (0, 1, 5, 11, 12, 36):
        earlier = minus_months(ANCHOR, months)
        assert months_between(earlier, ANCHOR) == months


def test_month_clamps_short_month():
    assert minus_months(date(2024, 3, 31), 1) == date(2024, 2, 29)


def test_empty_state_shape():
    values = to_features(CustomerState(customer_id=1), ANCHOR)
    assert set(values) == set(FEATURE_NAMES)
    assert values["order_count"] == 0
    assert values["day_since_last_order"] == 0
    assert values["flag_tenure_loyal"] is False


def test_order_aggregates():
    from src.feature_store.events import parse_event

    state = CustomerState(customer_id=1)
    for index in range(3):
        apply_event(state, parse_event({
            "type": "order_placed", "customer_id": 1,
            "event_time": f"2023-12-0{index + 1}T10:00:00",
            "cashback_amount": 10.0,
            "payment_mode": "upi", "category": "grocery",
        }))
    apply_event(state, parse_event({
        "type": "coupon_used", "customer_id": 1,
        "event_time": "2023-12-02T12:00:00", "count": 1,
    }))
    values = to_features(state, ANCHOR)
    assert values["order_count"] == 3
    assert values["coupon_used"] == 1
    assert values["cashback_amount"] == pytest.approx(30.0)
    assert values["day_since_last_order"] == 29
    assert values["pay_upi"] is True
    assert values["cat_grocery"] is True


def test_coupons_are_independent_from_orders():
    """Число купонов не ограничено числом заказов.

    Это не гипотеза, а свойство витрины: часть строк имеет купонов больше,
    чем заказов, потому что order_count импутировался медианой отдельно.
    Тест фиксирует, что агрегатор это воспроизводит.
    """
    from src.feature_store.events import parse_event

    state = CustomerState(customer_id=1)
    apply_event(state, parse_event({
        "type": "order_placed", "customer_id": 1,
        "event_time": "2023-12-01T10:00:00",
        "payment_mode": "upi", "category": "grocery",
    }))
    apply_event(state, parse_event({
        "type": "coupon_used", "customer_id": 1,
        "event_time": "2023-12-02T12:00:00", "count": 7,
    }))
    values = to_features(state, ANCHOR)
    assert values["order_count"] == 1
    assert values["coupon_used"] == 7


def test_store_has_coupons_above_orders(features):
    """Факт, из которого выросло решение: в витрине купоны обгоняют заказы."""
    above = (features["coupon_used"] > features["order_count"]).sum()
    imputed = ((features["coupon_used"] > features["order_count"])
               & features["order_count_is_null"]).sum()
    assert above > 0, "купоны ни разу не превышают заказы — трактовка под вопросом"
    assert imputed > 0, (
        f"превышений {above}, но ни одно не связано с импутацией order_count")


def test_preference_is_last_wins():
    from src.feature_store.events import parse_event

    state = CustomerState(customer_id=1)
    for device in ("mobile_phone", "computer"):
        apply_event(state, parse_event({
            "type": "app_session", "customer_id": 1,
            "event_time": "2023-12-01T10:00:00",
            "hours": 1.5, "device": device,
        }))
    values = to_features(state, ANCHOR)
    assert values["dev_computer"] is True
    assert values["dev_mobile_phone"] is False
    assert values["number_of_device_registered"] == 2
    assert values["hour_spend_on_app"] == 3


def test_unknown_category_expands_to_zeros():
    values = to_features(CustomerState(customer_id=1), ANCHOR)
    for column in (DEVICE_COLUMNS, PAYMENT_COLUMNS, CATEGORY_COLUMNS,
                   MARITAL_COLUMNS, GENDER_COLUMNS):
        assert not any(values[column_name] for column_name in column.values())


def test_day_since_last_order_ages():
    """Признак стареет сам — витрина этого не умеет."""
    from src.feature_store.events import parse_event

    state = CustomerState(customer_id=1)
    apply_event(state, parse_event({
        "type": "order_placed", "customer_id": 1,
        "event_time": "2023-12-01T10:00:00", "payment_mode": "upi",
        "category": "grocery",
    }))
    first = to_features(state, date(2024, 1, 1))["day_since_last_order"]
    later = to_features(state, date(2024, 2, 1))["day_since_last_order"]
    assert later - first == 31


def test_replay_reproduces_store(features):
    """Проигрывание событий даёт те же признаки, что лежат в витрине."""
    columns = list(FEATURE_NAMES)
    mismatches: list[tuple[int, str, object, object]] = []
    for _, row in features.iterrows():
        produced = replay_row(row, ANCHOR)
        for column in columns:
            if column == "flag_tenure_new":
                continue          # порог уточняется отдельным тестом
            expected = row[column]
            actual = produced[column]
            if isinstance(expected, bool) or isinstance(actual, bool):
                same = bool(expected) == bool(actual)
            elif column in ("cashback_amount", "order_amount_hike_fromlast_year"):
                same = abs(float(expected) - float(actual)) < 0.011
            else:
                same = int(expected) == int(actual)
            if not same:
                mismatches.append((int(row["customer_id"]), column,
                                   expected, actual))
    assert not mismatches, f"расхождений {len(mismatches)}, первые: {mismatches[:5]}"


def test_tenure_flags_match_store(features):
    """Оба флага стажа — точные разрезы шкалы, а не произвольные метки.

    Порог не вписан в ожидание, а выводится из данных: тест проверяет,
    что флаг сводится к условию tenure < N, и отдельно — что N совпадает
    с константой реестра. Так расхождение видно дважды.
    """
    tenure = features["tenure"].astype(int).to_numpy()
    is_new = features["flag_tenure_new"].astype(bool).to_numpy()
    is_loyal = features["flag_tenure_loyal"].astype(bool).to_numpy()

    assert not (is_new & is_loyal).any(), "флаги стажа пересекаются"
    assert is_new.any(), "флаг новичка нигде не поднят"

    new_cut = int(tenure[is_new].max()) + 1
    assert ((tenure < new_cut) == is_new).all(), (
        f"флаг новичка не сводится к tenure < {new_cut}: у поднятых стаж "
        f"от {int(tenure[is_new].min())} до {int(tenure[is_new].max())}, "
        f"у прочих от {int(tenure[~is_new].min())}")
    assert new_cut == TENURE_NEW_THRESHOLD

    assert ((tenure >= TENURE_LOYAL_THRESHOLD) == is_loyal).all(), (
        "флаг лояльности не сводится к tenure >= "
        f"{TENURE_LOYAL_THRESHOLD}")

    # зазор между флагами: зона, не размеченная ни одним из них
    middle = tenure[(tenure >= new_cut) & (tenure < TENURE_LOYAL_THRESHOLD)]
    assert middle.min() == new_cut
    assert middle.max() == TENURE_LOYAL_THRESHOLD - 1


def test_online_store_roundtrip():
    from src.feature_store.store import MemoryOnlineStore

    store = MemoryOnlineStore()
    state = CustomerState(customer_id=7)
    store.upsert(7, to_features(state, ANCHOR), state.to_dict(), ANCHOR)
    entity = store.get(7)
    assert entity["features"] == to_features(state, ANCHOR)
    assert entity["version"] == 1
    store.upsert(7, to_features(state, ANCHOR), state.to_dict(), ANCHOR)
    assert store.get(7)["version"] == 2
    assert store.count() == 1


def test_postgres_store_roundtrip():
    from src.feature_store.store import PostgresOnlineStore

    try:
        store = PostgresOnlineStore()
    except Exception as exc:
        pytest.skip(f"Postgres недоступен: {exc}")

    state = CustomerState(customer_id=999_001)
    store.upsert(999_001, to_features(state, ANCHOR), state.to_dict(), ANCHOR)
    entity = store.get(999_001)
    assert entity["features"]["order_count"] == 0
    assert entity["version"] >= 1
