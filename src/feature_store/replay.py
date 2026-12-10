"""Реконструкция потока событий из строки витрины.

Назначение — проверка контракта агрегации и первичное наполнение
онлайн-хранилища. Это не восстановление истории: реальных событий в
датасете нет. Реконструкция доказывает, что агрегатор и витрина
согласованы; она не доказывает, что настоящий поток выглядит так же.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta

import pandas as pd

from src.feature_store.registry import (
    CATEGORY_COLUMNS, DEVICE_COLUMNS, GENDER_COLUMNS, MARITAL_COLUMNS,
    PAYMENT_COLUMNS,
)
from src.feature_store.state import minus_months

_NULL_MAP = {
    "tenure_is_null": "tenure",
    "warehouse_to_home_is_null": "warehouse_to_home",
    "hour_spend_on_app_is_null": "hour_spend_on_app",
    "order_amount_hike_is_null": "order_amount_hike_fromlast_year",
    "coupon_used_is_null": "coupon_used",
    "order_count_is_null": "order_count",
}


def _label(mapping: dict[str, str], row: pd.Series) -> str:
    for value, column in mapping.items():
        if bool(row[column]):
            return value
    return "unknown"


def events_from_row(row: pd.Series, anchor: date) -> list[dict]:
    """События, при применении которых получается эта строка на дату anchor.

    Все расчёты ведутся в date, в datetime превращается только отметка
    события. Последний заказ всегда встаёт ровно на last_day: иначе
    воспроизведённый day_since_last_order разошёлся бы с витриной.
    """
    customer_id = int(row["customer_id"])
    tenure = int(row["tenure"])
    orders = int(row["order_count"])

    imputed: dict[str, float] = {}
    for flag, name in _NULL_MAP.items():
        if bool(row[flag]):
            imputed[name] = float(row[name])

    # без заказов дату последнего заказа вычислить не из чего: она
    # переносится готовым значением, иначе расчёт дал бы ноль
    if orders == 0:
        imputed["day_since_last_order"] = float(row["day_since_last_order"])

    signup = minus_months(anchor, tenure)
    start = datetime.combine(signup, time(0, 0))

    events: list[dict] = [{
        "type": "customer_registered",
        "customer_id": customer_id,
        "event_time": start.isoformat(),
        "signup_date": signup.isoformat(),
        "city_tier": int(row["city_tier"]),
        "gender": _label(GENDER_COLUMNS, row),
        "marital_status": _label(MARITAL_COLUMNS, row),
        "warehouse_to_home": int(row["warehouse_to_home"]),
        "number_of_address": int(row["number_of_address"]),
        "order_amount_hike_fromlast_year":
            float(row["order_amount_hike_fromlast_year"]),
        "satisfaction_score": int(row["satisfaction_score"]),
        "imputed": imputed,
    }]

    label = _label(DEVICE_COLUMNS, row)
    devices = int(row["number_of_device_registered"])
    for index in range(devices):
        events.append({
            "type": "app_session",
            "customer_id": customer_id,
            "event_time": (start + timedelta(minutes=index)).isoformat(),
            "hours": 0.0,
            # предпочтение задаёт последняя сессия, поэтому метка идёт
            # после служебных устройств
            "device": label if index == devices - 1 else f"extra_{index}",
        })

    events.append({
        "type": "app_session",
        "customer_id": customer_id,
        "event_time": (start + timedelta(hours=1)).isoformat(),
        "hours": float(row["hour_spend_on_app"]),
        "device": None,
    })

    if orders > 0:
        last_day = anchor - timedelta(days=int(row["day_since_last_order"]))
        first_day = min(
            max(start.date() + timedelta(days=1),
                last_day - timedelta(days=orders - 1)),
            last_day,
        )
        span = max((last_day - first_day).days, 0)
        payment = _label(PAYMENT_COLUMNS, row)
        category = _label(CATEGORY_COLUMNS, row)
        cashback = float(row["cashback_amount"])

        for index in range(orders):
            offset = 0 if orders == 1 else round(span * index / (orders - 1))
            event_time = datetime.combine(
                first_day + timedelta(days=offset), time(12, 0))
            events.append({
                "type": "order_placed",
                "customer_id": customer_id,
                "event_time": event_time.isoformat(),
                "cashback_amount": cashback if index == 0 else 0.0,
                "payment_mode": payment,
                "category": category,
            })

    # купоны — независимый счётчик. Витрина содержит строки, где купонов
    # больше, чем заказов, поэтому выводить их из order_count нельзя
    if "coupon_used" not in imputed and int(row["coupon_used"]) > 0:
        events.append({
            "type": "coupon_used",
            "customer_id": customer_id,
            "event_time": datetime.combine(
                anchor - timedelta(days=1), time(12, 0)).isoformat(),
            "count": int(row["coupon_used"]),
        })

    if int(row["complain"]) == 1:
        events.append({
            "type": "complaint_filed",
            "customer_id": customer_id,
            "event_time": datetime.combine(anchor, time(23, 0)).isoformat(),
            "satisfaction_score": int(row["satisfaction_score"]),
        })

    return events


def state_from_row(row: pd.Series, anchor: date) -> CustomerState:
    """Состояние клиента, полученное проигрыванием событий строки.

    Состояние нужно отдельно от признаков: по нему признаки можно
    пересчитать на другую дату, не имея исходных событий.
    """
    from src.feature_store.events import parse_event
    from src.feature_store.state import CustomerState, apply_event

    state = CustomerState(customer_id=int(row["customer_id"]))
    for payload in events_from_row(row, anchor):
        apply_event(state, parse_event(payload))
    return state


def replay_row(row: pd.Series, anchor: date) -> dict:
    """Признаки, полученные проигрыванием событий одной строки."""
    from src.feature_store.state import to_features

    return to_features(state_from_row(row, anchor), anchor)
