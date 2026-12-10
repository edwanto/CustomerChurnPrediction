"""Тесты на src/data/build_features.py.

Проверяют не результат в базе (это делают test_features.py и test_dedup.py),
а сам код, который этот результат создаёт: списки колонок, импутацию,
флаги пропусков и подстановку даты в историю.

Ни одного обращения к Postgres.
"""
from __future__ import annotations

import re

import pytest

from src.data.build_features import (
    INS_FEATURES,
    INS_LABELS,
    INS_SNAPSHOT,
    UPD_DICTIONARY,
    run,
)
from src.utils.config import ANCHOR_DATE

FEATURES_INSERTED = [
    "tenure", "city_tier", "warehouse_to_home", "hour_spend_on_app",
    "number_of_device_registered", "satisfaction_score", "number_of_address",
    "complain", "order_amount_hike_fromlast_year", "coupon_used",
    "order_count", "day_since_last_order", "cashback_amount",
]

MISSING_FLAGS = [
    "tenure_is_null", "warehouse_to_home_is_null", "hour_spend_on_app_is_null",
    "order_amount_hike_is_null", "coupon_used_is_null", "order_count_is_null",
]

MEDIAN_FEATURES = [
    "tenure", "warehouse_to_home", "hour_spend_on_app",
    "order_amount_hike_fromlast_year", "coupon_used", "order_count",
    "day_since_last_order",
]


# --- разбор SQL ----------------------------------------------------------

def _split_top_level(text: str) -> list[str]:
    """Делит по запятым уровня 0, не трогая скобки и строковые литералы."""
    parts, buf = [], []
    depth, quote = 0, None
    for ch in text:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
            buf.append(ch)
        elif ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())
    return [p for p in parts if p]


def _insert_columns(sql: str) -> list[str]:
    match = re.search(
        r"insert\s+into\s+\S+\s*\((.*?)\)\s*(?:with|select)",
        sql, re.S | re.I,
    )
    assert match, "не найден список колонок вставки"
    return _split_top_level(match.group(1))


def _select_expressions(sql: str) -> list[str]:
    """Выражения последнего SELECT верхнего уровня."""
    start = sql.rfind("select")
    assert start != -1, "не найден select"
    tail = sql[start + len("select"):]

    depth, quote, cut = 0, None, len(tail)
    low = tail.lower()
    for i, ch in enumerate(tail):
        if quote:
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and low.startswith("from", i):
            before = tail[i - 1] if i else " "
            after = tail[i + 4] if i + 4 < len(tail) else " "
            if not (before.isalnum() or before == "_") and \
               not (after.isalnum() or after == "_"):
                cut = i
                break
    return _split_top_level(tail[:cut])


# --- импутация -----------------------------------------------------------

def test_dictionary_gets_seven_medians():
    assert UPD_DICTIONARY.count("percentile_cont") == 7
    for name in MEDIAN_FEATURES:
        assert f"'{name}'" in UPD_DICTIONARY, name


def test_dictionary_update_writes_only_missing():
    assert "update features.feature_dictionary" in UPD_DICTIONARY
    assert "fill_value" in UPD_DICTIONARY
    assert "where d.feature_name = m.f" in UPD_DICTIONARY


def test_features_cte_has_seven_medians_and_five_modes():
    head = INS_FEATURES.split("),", 1)[0]        # CTE m
    assert head.count("percentile_cont") == 7
    assert head.count("mode() within group") == 5


def test_imputation_wraps_every_median_in_coalesce():
    """Каждое медианное значение используется как coalesce(c.x, m.median)."""
    for alias in ("md_tenure", "md_wh", "md_hour", "md_hike",
                  "md_coupon", "md_orders", "md_dslo"):
        assert f"m.{alias}" in INS_FEATURES, alias
    assert INS_FEATURES.count("coalesce") >= 12


# --- список колонок совпадает с select -----------------------------------

def test_insert_columns_match_select():
    columns = _insert_columns(INS_FEATURES)
    expressions = _select_expressions(INS_FEATURES)

    assert len(columns) == len(expressions) == 39
    assert columns[0] == "customer_id"
    assert columns[-1] == "load_id"
    assert expressions[0] == "customer_id"
    assert expressions[-1] == "load_id"


def test_feature_columns_are_all_present():
    columns = set(_insert_columns(INS_FEATURES))
    for name in FEATURES_INSERTED:
        assert name in columns, name


def test_missing_flags_present_in_both_lists():
    columns = _insert_columns(INS_FEATURES)
    expressions = " ".join(_select_expressions(INS_FEATURES))
    for flag in MISSING_FLAGS:
        assert flag in columns, flag
        assert flag in expressions, flag


def test_tenure_flags_present():
    columns = _insert_columns(INS_FEATURES)
    assert "flag_tenure_new" in columns
    assert "flag_tenure_loyal" in columns


def test_one_hot_levels_declared():
    columns = _insert_columns(INS_FEATURES)
    devices = [c for c in columns if c.startswith("dev_")]
    pays = [c for c in columns if c.startswith("pay_")]
    cats = [c for c in columns if c.startswith("cat_")]
    marital = [c for c in columns if c.startswith("marital_")]
    gender = [c for c in columns if c.startswith("gender_")]

    assert len(devices) == 2
    assert len(pays) == 5
    assert len(cats) == 5
    assert len(marital) == 3
    assert gender == ["gender_male"]


def test_one_hot_count_matches_categories():
    """5 + 5 + 2 + 3 + 1 one-hot, 13 непрерывных, итого 29 + 6 флагов + 2 дат."""
    columns = _insert_columns(INS_FEATURES)
    one_hot = [c for c in columns
               if c.startswith(("dev_", "pay_", "cat_", "marital_", "gender_"))]
    assert len(one_hot) == 16
    assert len(columns) == 1 + 13 + 16 + 6 + 2 + 1   # id + признаки + флаги + дат + load


def test_registry_names_are_all_in_insert():
    """37 признаков Feature Store должны совпадать с колонками витрины."""
    from src.feature_store.registry import FEATURE_NAMES

    columns = set(_insert_columns(INS_FEATURES))
    missing = sorted(set(FEATURE_NAMES) - columns)
    assert not missing, f"нет в витрине: {missing}"
    assert len(FEATURE_NAMES) == 37


# --- метки и история -----------------------------------------------------

def test_labels_come_from_cleaned():
    assert "mart.churn_labels" in INS_LABELS
    assert "from cleaned.customers" in INS_LABELS
    columns = _insert_columns(INS_LABELS)
    assert columns == ["customer_id", "churn", "source", "load_id"]


def test_snapshot_uses_anchor_and_infinity():
    assert f"date '{ANCHOR_DATE}'" in INS_SNAPSHOT
    assert "date 'infinity'" in INS_SNAPSHOT
    assert "mart.customer_snapshot" in INS_SNAPSHOT


def test_snapshot_has_no_placeholders():
    assert "{" not in INS_SNAPSHOT
    assert "}" not in INS_SNAPSHOT


def test_snapshot_columns_match_select():
    columns = _insert_columns(INS_SNAPSHOT)
    expressions = _select_expressions(INS_SNAPSHOT)
    assert len(columns) == len(expressions) == 16
    assert columns[:3] == ["customer_id", "valid_from", "valid_to"]
    assert expressions[1] == f"date '{ANCHOR_DATE}'"
    assert expressions[2] == "date 'infinity'"


# --- run() ---------------------------------------------------------------

def test_run_returns_counts_and_prints(monkeypatch, capsys):
    calls = {}

    def fake_statements(statements, engine=None):
        calls["statements"] = statements
        calls["engine"] = engine

    values = iter([5074, 5074, 5074, 0])

    def fake_scalar(sql, engine=None):
        calls.setdefault("scalar_calls", 0)
        calls["scalar_calls"] += 1
        return next(values)

    monkeypatch.setattr(
        "src.data.build_features.run_statements", fake_statements)
    monkeypatch.setattr("src.data.build_features.scalar", fake_scalar)

    sentinel = object()
    result = run(engine=sentinel)

    assert result == (5074, 5074, 5074)
    assert calls["engine"] is sentinel
    assert len(calls["statements"]) == 4
    assert calls["scalar_calls"] == 4

    out = capsys.readouterr().out
    assert "features: 5074 строк" in out
    assert "NULL после импутации: 0" in out
    assert "mart: меток 5074, версий 5074" in out


def test_run_creates_engine_when_none(monkeypatch):
    created = []
    monkeypatch.setattr(
        "src.data.build_features.get_engine",
        lambda: created.append(True) or object(),
    )
    monkeypatch.setattr(
        "src.data.build_features.run_statements",
        lambda statements, engine=None: None,
    )
    values = iter([1, 1, 1, 0])
    monkeypatch.setattr(
        "src.data.build_features.scalar",
        lambda sql, engine=None: next(values),
    )

    assert run() == (1, 1, 1)
    assert created == [True]
