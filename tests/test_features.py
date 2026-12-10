"""Контракт витрины features.customer_features."""
import pytest

from src.utils.config import EXPECTED_CLEANED, EXPECTED_POSITIVES

KEY, LABEL = "customer_id", "churn"
TECH = {"load_id", "ingest_id", "batch_id", "run_id", "created_at",
        "source", "loaded_at"}

NULL_FLAGS = ["tenure_is_null", "warehouse_to_home_is_null",
              "hour_spend_on_app_is_null", "order_amount_hike_is_null",
              "coupon_used_is_null", "order_count_is_null"]
TEN_FLAGS = ["flag_tenure_new", "flag_tenure_loyal"]


def feature_cols(df):
    return [c for c in df.columns if c != KEY and c.lower() not in TECH]


def test_row_count(features):
    assert len(features) == EXPECTED_CLEANED


def test_key_unique(features):
    assert features[KEY].is_unique
    assert features[KEY].notna().all()


def test_no_nulls(features):
    assert int(features.isna().sum().sum()) == 0


def test_n_features(features):
    assert len(feature_cols(features)) == 37


def test_tech_columns_excluded(features):
    assert not set(feature_cols(features)) & TECH


def test_flags_present(features):
    assert set(NULL_FLAGS + TEN_FLAGS) <= set(feature_cols(features))


def test_flags_binary(features):
    for c in NULL_FLAGS + TEN_FLAGS:
        assert features[c].nunique() == 2, c
        assert set(features[c].astype(int).unique()) <= {0, 1}, c


def test_loyal_flag_matches_tenure(features):
    assert (features["flag_tenure_loyal"].astype(bool)
            == (features["tenure"] >= 12)).all()


def test_labels_align(features, labels):
    assert labels[KEY].is_unique
    assert LABEL in labels.columns
    assert set(features[KEY]) == set(labels[KEY])


def test_positives(labels):
    assert int(labels[LABEL].sum()) == EXPECTED_POSITIVES


@pytest.mark.xfail(
    reason="известный дефект партии: счётные признаки сдвинуты на +1 "
           "между половинами файла, см. §8.7 отчёта")
def test_store_homogeneous(features):
    """Половины витрины должны быть одной популяцией.

    Регрессионный тест на находку блока 3: медианы счётных признаков
    не должны различаться между первой и второй половиной файла.
    """
    n = len(features) // 2
    a, b = features.iloc[:n], features.iloc[n:]

    count_cols = ["order_count", "coupon_used", "hour_spend_on_app",
                  "number_of_device_registered", "number_of_address",
                  "warehouse_to_home", "order_amount_hike_fromlast_year"]

    bad = [(c, float(a[c].median()), float(b[c].median()))
           for c in count_cols
           if c in features.columns and b[c].median() - a[c].median() >= 1]

    assert not bad, (
        f"половины витрины различаются по счётным признакам: {bad}. "
        "Проверьте конвенцию подсчёта в партии.")
    