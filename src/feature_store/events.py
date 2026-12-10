"""Схемы событий.

Типы событий выведены из того, какие признаки есть в витрине: каждое
событие существует потому, что меняет хотя бы один признак. Ничего не
добавлено «на будущее».
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _Event(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    customer_id: int
    event_time: datetime


class CustomerRegistered(_Event):
    type: Literal["customer_registered"]
    signup_date: date
    city_tier: int | None = None
    gender: str | None = None
    marital_status: str | None = None
    warehouse_to_home: int | None = None
    number_of_address: int | None = None
    order_amount_hike_fromlast_year: float | None = None
    satisfaction_score: int | None = None
    imputed: dict[str, float] = Field(default_factory=dict)


class ProfileUpdated(_Event):
    type: Literal["profile_updated"]
    marital_status: str | None = None
    number_of_address: int | None = None
    warehouse_to_home: int | None = None


class AppSession(_Event):
    type: Literal["app_session"]
    hours: float = Field(ge=0)
    # None означает «сессия без сведений об устройстве»: так учитываются
    # часы, не искажая число устройств и предпочтение
    device: str | None = None


class OrderPlaced(_Event):
    type: Literal["order_placed"]
    cashback_amount: float = Field(default=0.0, ge=0)
    payment_mode: str
    category: str
    order_amount_hike_fromlast_year: float | None = None


class CouponUsed(_Event):
    """Начисление купонов отдельным событием.

    Отдельное событие, а не флаг заказа. Соглашение coupons <= orders
    данные подтверждают: среди 4831 строки с настоящим order_count
    нарушений нет. Но в 77 строках из 5074 (1.5%) order_count был
    импутирован медианой, а coupon_used сохранился настоящим, и там
    ограничение нарушено. Модель «купон — свойство заказа» такую строку
    выразить не может, поэтому счётчик ведётся независимо.
    """
    type: Literal["coupon_used"]
    count: int = Field(default=1, ge=1)


class ComplaintFiled(_Event):
    type: Literal["complaint_filed"]
    satisfaction_score: int | None = None


EVENT_TYPES = {
    "customer_registered": CustomerRegistered,
    "profile_updated": ProfileUpdated,
    "app_session": AppSession,
    "order_placed": OrderPlaced,
    "coupon_used": CouponUsed,
    "complaint_filed": ComplaintFiled,
}


def parse_event(payload: dict):
    kind = payload.get("type")
    model = EVENT_TYPES.get(kind)
    if model is None:
        raise ValueError(
            f"неизвестный тип события {kind!r}; известны {sorted(EVENT_TYPES)}")
    return model.model_validate(payload)
