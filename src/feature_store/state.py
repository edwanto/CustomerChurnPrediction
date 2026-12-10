"""Состояние клиента и вычисление признаков из него.

Состояние — это то, что нельзя пересчитать без истории: накопленные суммы,
последние значения, даты. Признаки вычисляются из состояния в момент запроса,
поэтому день с последнего заказа честно стареет.
"""
from __future__ import annotations

from calendar import monthrange
from dataclasses import dataclass, field
from datetime import date, datetime

from src.feature_store.registry import (
    CATEGORY_COLUMNS, DEVICE_COLUMNS, FEATURE_NAMES, GENDER_COLUMNS,
    MARITAL_COLUMNS, PAYMENT_COLUMNS, TENURE_LOYAL_THRESHOLD,
    TENURE_NEW_THRESHOLD,
)


def months_between(start: date, end: date) -> int:
    """Полных месяцев между датами."""
    if start > end:
        return -months_between(end, start)
    months = (end.year - start.year) * 12 + (end.month - start.month)
    if end.day < start.day:
        months -= 1
    return max(months, 0)


def minus_months(day: date, count: int) -> date:
    """Дата на count месяцев раньше; день подрезается по длине месяца."""
    total = day.year * 12 + (day.month - 1) - count
    year, month_index = divmod(total, 12)
    month = month_index + 1
    return date(year, month, min(day.day, monthrange(year, month)[1]))


@dataclass
class CustomerState:
    customer_id: int
    registered: bool = False
    signup_date: date | None = None
    city_tier: int | None = None
    gender: str = "unknown"
    marital_status: str = "unknown"
    warehouse_to_home: int = 0
    number_of_address: int = 0
    devices: set[str] = field(default_factory=set)
    preferred_device: str = "unknown"
    preferred_payment: str = "unknown"
    preferred_category: str = "unknown"
    hours: float = 0.0
    order_count: int = 0
    coupon_used: int = 0
    cashback: float = 0.0
    last_order_at: date | None = None
    complain: int = 0
    satisfaction: int = 0
    hike: float = 0.0
    # импутированные значения хранятся явно, чтобы подача совпадала с обучением
    imputed: dict[str, float] = field(default_factory=dict)
    last_event_at: str | None = None

    def last_event_date(self) -> date | None:
        """Дата самого позднего события, вошедшего в состояние.

        Раньше неё признаков не существует: состояние хранит только итог,
        а не историю, и откатить его нечем.
        """
        candidates = [d for d in (self.signup_date, self.last_order_at) if d]
        if self.last_event_at:
            candidates.append(datetime.fromisoformat(self.last_event_at).date())
        return max(candidates) if candidates else None    

    def last_event_date(self) -> date | None:
        """Дата самого позднего события, вошедшего в состояние.

        Раньше неё признаков не существует: состояние хранит только итог,
        а не историю, и откатить его нечем.
        """
        candidates = [d for d in (self.signup_date, self.last_order_at) if d]
        if self.last_event_at:
            candidates.append(datetime.fromisoformat(self.last_event_at).date())
        return max(candidates) if candidates else None

    def to_dict(self) -> dict:
        data = {k: v for k, v in self.__dict__.items()}
        data["devices"] = sorted(self.devices)
        for key in ("signup_date", "last_order_at"):
            if data[key] is not None:
                data[key] = data[key].isoformat()
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "CustomerState":
        data = dict(data)
        data["devices"] = set(data.get("devices") or [])
        for key in ("signup_date", "last_order_at"):
            if data.get(key):
                data[key] = date.fromisoformat(data[key])
        return cls(**data)


def apply_event(state: CustomerState, event) -> CustomerState:
    """Применяет событие к состоянию. Возвращает то же состояние."""
    from src.feature_store.events import (
        AppSession, ComplaintFiled, CouponUsed, CustomerRegistered,
        OrderPlaced, ProfileUpdated,
    )

    day = event.event_time.date()
    state.last_event_at = event.event_time.isoformat()

    if isinstance(event, CustomerRegistered):
        state.registered = True
        state.signup_date = event.signup_date
        state.city_tier = event.city_tier
        state.gender = event.gender or "unknown"
        state.marital_status = event.marital_status or "unknown"
        state.warehouse_to_home = event.warehouse_to_home or 0
        state.number_of_address = event.number_of_address or 0
        state.hike = event.order_amount_hike_fromlast_year or 0.0
        state.imputed = dict(event.imputed or {})
        if event.satisfaction_score is not None:
            state.satisfaction = event.satisfaction_score

    elif isinstance(event, ProfileUpdated):
        if event.marital_status is not None:
            state.marital_status = event.marital_status
        if event.number_of_address is not None:
            state.number_of_address = event.number_of_address
        if event.warehouse_to_home is not None:
            state.warehouse_to_home = event.warehouse_to_home

    elif isinstance(event, AppSession):
        state.hours += event.hours
        if event.device is not None:
            state.devices.add(event.device)
            state.preferred_device = event.device

    elif isinstance(event, OrderPlaced):
        state.order_count += 1
        state.cashback += event.cashback_amount
        state.last_order_at = day
        state.preferred_payment = event.payment_mode
        state.preferred_category = event.category
        if event.order_amount_hike_fromlast_year is not None:
            state.hike = event.order_amount_hike_fromlast_year

    elif isinstance(event, CouponUsed):
        state.coupon_used += event.count

    elif isinstance(event, ComplaintFiled):
        state.complain = 1
        if event.satisfaction_score is not None:
            state.satisfaction = event.satisfaction_score

    return state


def _expand(mapping: dict[str, str], value: str) -> dict[str, bool]:
    return {column: (value == key) for key, column in mapping.items()}


def to_features(state: CustomerState, as_of: date) -> dict[str, float]:
    """37 значений признаков на дату as_of."""
    imputed = state.imputed
    tenure = int(imputed.get("tenure", 0))
    if "tenure" not in imputed and state.signup_date is not None:
        tenure = months_between(state.signup_date, as_of)

    hours = imputed.get("hour_spend_on_app", state.hours)
    orders = int(imputed.get("order_count", state.order_count))
    coupons = int(imputed.get("coupon_used", state.coupon_used))
    hike = float(imputed.get("order_amount_hike_fromlast_year", state.hike))
    warehouse = int(imputed.get("warehouse_to_home", state.warehouse_to_home))

    if state.last_order_at is not None:
        days = (as_of - state.last_order_at).days
    else:
        days = int(imputed.get("day_since_last_order", 0))

    features: dict[str, float] = {
        "tenure": tenure,
        "city_tier": int(state.city_tier or 0),
        "warehouse_to_home": warehouse,
        "hour_spend_on_app": int(round(hours)),
        "number_of_device_registered": max(len(state.devices), 0),
        "satisfaction_score": int(state.satisfaction),
        "number_of_address": int(state.number_of_address),
        "complain": int(state.complain),
        "order_amount_hike_fromlast_year": hike,
        "coupon_used": coupons,
        "order_count": orders,
        "day_since_last_order": days,
        "cashback_amount": float(round(state.cashback, 2)),
    }
    features.update(_expand(DEVICE_COLUMNS, state.preferred_device))
    features.update(_expand(PAYMENT_COLUMNS, state.preferred_payment))
    features.update(_expand(CATEGORY_COLUMNS, state.preferred_category))
    features.update(_expand(MARITAL_COLUMNS, state.marital_status))
    features.update(_expand(GENDER_COLUMNS, state.gender))

    features["tenure_is_null"] = "tenure" in imputed
    features["warehouse_to_home_is_null"] = "warehouse_to_home" in imputed
    features["hour_spend_on_app_is_null"] = "hour_spend_on_app" in imputed
    features["order_amount_hike_is_null"] = "order_amount_hike_fromlast_year" in imputed
    features["coupon_used_is_null"] = "coupon_used" in imputed
    features["order_count_is_null"] = "order_count" in imputed

    features["flag_tenure_new"] = tenure < TENURE_NEW_THRESHOLD
    features["flag_tenure_loyal"] = tenure >= TENURE_LOYAL_THRESHOLD

    missing = set(FEATURE_NAMES) - set(features)
    extra = set(features) - set(FEATURE_NAMES)
    if missing or extra:
        raise RuntimeError(f"реестр и расчёт разошлись: {missing}, {extra}")
    return {name: features[name] for name in FEATURE_NAMES}
