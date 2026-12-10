"""Реестр признаков.

Единственное место, где сказано, откуда берётся каждый признак. Витрина,
API и агрегатор сверяются с этим списком, а не со своими копиями.

Происхождение:
  EVENT   — накапливается из потока событий;
  PROFILE — приходит готовым значением в событии профиля.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Origin(str, Enum):
    EVENT = "event"
    PROFILE = "profile"


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    origin: Origin
    dtype: str
    note: str


_SPECS: list[tuple[str, Origin, str, str]] = [
    # 13 числовых
    ("tenure", Origin.EVENT, "int", "полных месяцев от регистрации до даты расчёта"),
    ("city_tier", Origin.PROFILE, "int", "категория города из профиля"),
    ("warehouse_to_home", Origin.PROFILE, "int", "расстояние до склада"),
    ("hour_spend_on_app", Origin.EVENT, "int", "накопленные часы в приложении"),
    ("number_of_device_registered", Origin.EVENT, "int", "число разных устройств"),
    ("satisfaction_score", Origin.EVENT, "int", "последняя выставленная оценка"),
    ("number_of_address", Origin.EVENT, "int", "число адресов доставки"),
    ("complain", Origin.EVENT, "int", "была ли хотя бы одна жалоба"),
    ("order_amount_hike_fromlast_year", Origin.PROFILE, "float", "изменение суммы заказа, %"),
    ("coupon_used", Origin.EVENT, "int",
     "накопленное число купонов; в 77 строках из 5074 превышает заказы — "
     "все они с импутированным order_count"),
    ("order_count", Origin.EVENT, "int", "накопленное число заказов"),
    ("day_since_last_order", Origin.EVENT, "int", "дней от последнего заказа до даты расчёта"),
    ("cashback_amount", Origin.EVENT, "float", "накопленный кэшбэк"),
    # 16 индикаторов категорий
    ("dev_mobile_phone", Origin.EVENT, "bool", "последний вход с телефона"),
    ("dev_computer", Origin.EVENT, "bool", "последний вход с компьютера"),
    ("pay_credit_card", Origin.EVENT, "bool", "последняя оплата картой"),
    ("pay_debit_card", Origin.EVENT, "bool", "последняя оплата дебетовой"),
    ("pay_e_wallet", Origin.EVENT, "bool", "последняя оплата кошельком"),
    ("pay_upi", Origin.EVENT, "bool", "последняя оплата через UPI"),
    ("pay_cash_on_delivery", Origin.EVENT, "bool", "последняя оплата при получении"),
    ("cat_laptop_accessory", Origin.EVENT, "bool", "последняя категория заказа"),
    ("cat_mobile_phone", Origin.EVENT, "bool", "последняя категория заказа"),
    ("cat_fashion", Origin.EVENT, "bool", "последняя категория заказа"),
    ("cat_grocery", Origin.EVENT, "bool", "последняя категория заказа"),
    ("cat_others", Origin.EVENT, "bool", "последняя категория заказа"),
    ("marital_single", Origin.PROFILE, "bool", "семейное положение"),
    ("marital_married", Origin.PROFILE, "bool", "семейное положение"),
    ("marital_divorced", Origin.PROFILE, "bool", "семейное положение"),
    ("gender_male", Origin.PROFILE, "bool", "пол"),
    # 6 индикаторов пропуска
    ("tenure_is_null", Origin.PROFILE, "bool", "стаж был импутирован"),
    ("warehouse_to_home_is_null", Origin.PROFILE, "bool", "расстояние было импутировано"),
    ("hour_spend_on_app_is_null", Origin.PROFILE, "bool", "часы были импутированы"),
    ("order_amount_hike_is_null", Origin.PROFILE, "bool", "изменение суммы было импутировано"),
    ("coupon_used_is_null", Origin.PROFILE, "bool", "купонов было импутировано"),
    ("order_count_is_null", Origin.PROFILE, "bool", "заказов было импутировано"),
    # 2 флага стажа
    ("flag_tenure_new", Origin.EVENT, "bool", "стаж ниже 2 месяцев"),
    ("flag_tenure_loyal", Origin.EVENT, "bool", "стаж не ниже 12 месяцев"),
]

REGISTRY: dict[str, FeatureSpec] = {
    name: FeatureSpec(name, origin, dtype, note)
    for name, origin, dtype, note in _SPECS
}

FEATURE_NAMES: tuple[str, ...] = tuple(REGISTRY)
EVENT_FEATURES: tuple[str, ...] = tuple(
    n for n, s in REGISTRY.items() if s.origin is Origin.EVENT)

assert len(FEATURE_NAMES) == 37, len(FEATURE_NAMES)

# Однозначное соответствие «значение категории -> колонка-индикатор».
# Отброшенная при раскрытии базовая категория в словарь не входит:
# ей соответствует строка "unknown", при которой все индикаторы False.
DEVICE_COLUMNS = {"mobile_phone": "dev_mobile_phone", "computer": "dev_computer"}
PAYMENT_COLUMNS = {
    "credit_card": "pay_credit_card",
    "debit_card": "pay_debit_card",
    "e_wallet": "pay_e_wallet",
    "upi": "pay_upi",
    "cash_on_delivery": "pay_cash_on_delivery",
}
CATEGORY_COLUMNS = {
    "laptop_accessory": "cat_laptop_accessory",
    "mobile_phone": "cat_mobile_phone",
    "fashion": "cat_fashion",
    "grocery": "cat_grocery",
    "others": "cat_others",
}
MARITAL_COLUMNS = {
    "single": "marital_single",
    "married": "marital_married",
    "divorced": "marital_divorced",
}
GENDER_COLUMNS = {"male": "gender_male"}

# Границы флагов стажа. Установлены по витрине, а не выбраны:
# flag_tenure_new поднят только при tenure 0 и 1, flag_tenure_loyal —
# при tenure >= 12. Зона 2..11 не размечена ни одним флагом.
TENURE_NEW_THRESHOLD = 2
TENURE_LOYAL_THRESHOLD = 12

# Индикатор пропуска -> колонка, значение которой было импутировано.
# Имена не выводятся механически: order_amount_hike_is_null относится
# к order_amount_hike_fromlast_year, поэтому «срезать суффикс» нельзя —
# именно на этом сломался эксперимент с нативными NaN.
NULL_FLAG_COLUMNS = {
    "tenure_is_null": "tenure",
    "warehouse_to_home_is_null": "warehouse_to_home",
    "hour_spend_on_app_is_null": "hour_spend_on_app",
    "order_amount_hike_is_null": "order_amount_hike_fromlast_year",
    "coupon_used_is_null": "coupon_used",
    "order_count_is_null": "order_count",
}
