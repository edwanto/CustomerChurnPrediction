"""Дедупликация cleaned.v_dedup.

Важно: customer_id уникален на всех 5630 строках, поэтому rn НЕ нумерует
повторы записи одного клиента. Ключ разбиения для row_number() — набор
признаков. Тесты проверяют наблюдаемые свойства и не опираются на текст
определения view.
"""
import pandas as pd
import pytest

from src.utils.config import EXPECTED_CLEANED

KEY = "customer_id"
TECH_VIEW = {"load_id", "row_num", "rn", "kept_row_num"}
REJECTED = 556


def feat_cols(df):
    return [c for c in df.columns
            if c != KEY
            and c.lower() != "churn"
            and c.lower() not in TECH_VIEW]


def feat_hash(df):
    joined = (df[feat_cols(df)]
              .astype("string")
              .fillna("<NA>")
              .agg("|".join, axis=1))
    return pd.util.hash_pandas_object(joined, index=False).to_numpy()


def test_raw_count(dedup_raw):
    assert len(dedup_raw) == EXPECTED_CLEANED + REJECTED


def test_kept_count(dedup):
    assert len(dedup) == EXPECTED_CLEANED


def test_rejected_count(dedup_raw, dedup):
    assert len(dedup_raw) - len(dedup) == REJECTED


def test_key_unique_throughout(dedup_raw):
    """customer_id уникален и среди отклонённых строк тоже."""
    assert dedup_raw[KEY].is_unique
    assert dedup_raw[KEY].nunique() == len(dedup_raw)


def test_rejected_are_distinct_customers(dedup_raw):
    """Отклонённые строки принадлежат клиентам, которых нет среди оставленных.

    Дедупликация работала в пространстве признаков, а не записей:
    556 клиентов с точным совпадением вектора признаков исключены из выборки.
    """
    kept = set(dedup_raw.loc[dedup_raw["rn"] == 1, KEY])
    rejected = set(dedup_raw.loc[dedup_raw["rn"] > 1, KEY])
    assert not (kept & rejected), "ключ встречается и в оставленных, и в отклонённых"


def test_rejected_match_kept_features(dedup_raw):
    """Каждая отклонённая строка совпадает признаками с какой-то оставленной."""
    kept = set(feat_hash(dedup_raw[dedup_raw["rn"] == 1]))
    dup = dedup_raw[dedup_raw["rn"] > 1]
    missing = [h for h in feat_hash(dup) if h not in kept]
    assert not missing, (
        f"{len(missing)} отклонённых строк не имеют пары среди rn = 1")


def test_kept_unique_by_features(dedup):
    """После rn = 1 повторов по признакам нет."""
    assert len(set(feat_hash(dedup))) == len(dedup)


def test_kept_row_num_points_to_kept(dedup_raw):
    """kept_row_num ссылается на строку, которая осталась в выборке."""
    assert dedup_raw["kept_row_num"].notna().all()
    kept_rows = set(dedup_raw.loc[dedup_raw["rn"] == 1, "row_num"])
    bad = ~dedup_raw["kept_row_num"].isin(kept_rows)
    assert not bad.any(), f"{int(bad.sum())} ссылок на несохранённые строки"


def test_feature_count(dedup):
    assert len(feat_cols(dedup)) == 18


def test_dedup_idempotent(dedup):
    twice = dedup[dedup["rn"] == 1]
    assert len(twice) == len(dedup)
    assert set(twice[KEY]) == set(dedup[KEY])