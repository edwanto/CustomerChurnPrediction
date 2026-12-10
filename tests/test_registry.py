"""Согласованность словаря признаков с константами config.

37 признаков модели не равны 18 колонкам источника: категориальные
колонки раскрываются в наборы индикаторов. Здесь эта арифметика
зафиксирована, чтобы расхождение падало тестом, а не всплывало
в отчёте через полгода.
"""
import pytest

from src.feature_store import registry as reg
from src.utils.config import N_SOURCE_FEATURES, N_STORE_FEATURES


def test_registry_has_37_features():
    assert len(reg.FEATURE_NAMES) == 37
    assert len(reg.REGISTRY) == 37
    assert len(set(reg.FEATURE_NAMES)) == 37


def test_origin_split():
    event = [s for s in reg.REGISTRY.values() if s.origin is reg.Origin.EVENT]
    profile = [s for s in reg.REGISTRY.values() if s.origin is reg.Origin.PROFILE]
    assert len(event) == 24
    assert len(profile) == 13
    assert len(event) + len(profile) == 37


def test_dtype_split():
    numeric = [s for s in reg.REGISTRY.values() if s.dtype in ("int", "float")]
    boolean = [s for s in reg.REGISTRY.values() if s.dtype == "bool"]
    assert len(numeric) == 13
    assert len(boolean) == 24


def test_null_and_tenure_flags():
    nulls = [n for n in reg.FEATURE_NAMES if n.endswith("_is_null")]
    tenure = [n for n in reg.FEATURE_NAMES if n.startswith("flag_tenure_")]
    assert len(nulls) == 6
    assert len(tenure) == 2


def test_source_columns_arithmetic():
    """18 колонок источника -> 29 признаков -> 37 с флагами.

    Раскрытие категорий берётся из словарей реестра, а не из литералов:
    если в словарь добавят уровень, тест это заметит.
    """
    expansions = (
        (len(reg.DEVICE_COLUMNS) - 1)      # 1
        + (len(reg.PAYMENT_COLUMNS) - 1)   # 4
        + (len(reg.CATEGORY_COLUMNS) - 1)  # 4
        + (len(reg.MARITAL_COLUMNS) - 1)   # 2
        + (len(reg.GENDER_COLUMNS) - 1)    # 0
    )
    assert expansions == 11

    flags = 8                          # 6 индикаторов пропуска + 2 флага стажа
    raw = len(reg.FEATURE_NAMES) - flags
    assert raw == 29
    assert raw - expansions == N_SOURCE_FEATURES == 18


def test_tenure_thresholds_match_flags():
    assert reg.TENURE_NEW_THRESHOLD == 2
    assert reg.TENURE_LOYAL_THRESHOLD == 12


@pytest.fixture(scope="module")
def db_ok():
    from src.utils.db import check_connection
    ok, _ = check_connection()
    if not ok:
        pytest.skip("Postgres недоступен")
    return True


def test_store_feature_count_matches_dictionary(db_ok):
    """N_STORE_FEATURES сверяется с features.feature_dictionary.

    Без базы тест пропускается, а не падает: число проверяется
    и независимо, C-проверкой в checks.py по тем же данным.
    """
    from src.utils.db import scalar
    n = scalar("select count(*) from features.feature_dictionary "
               "where in_feature_store")
    assert int(n) == N_STORE_FEATURES == 11


def test_null_flags_map_to_existing_features():
    flags = [n for n in reg.FEATURE_NAMES if n.endswith("_is_null")]
    assert set(flags) == set(reg.NULL_FLAG_COLUMNS), (
        set(flags) ^ set(reg.NULL_FLAG_COLUMNS))
    for flag, col in reg.NULL_FLAG_COLUMNS.items():
        assert col in reg.REGISTRY, f"{flag} -> {col}: колонки нет в реестре"
