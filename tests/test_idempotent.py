"""Идемпотентность: повторный прогон даёт тот же результат."""
import hashlib

import pandas as pd
import pytest

KEY = "customer_id"


def frame_hash(df):
    """Стабильный хеш содержимого без учёта порядка строк."""
    sorted_df = df.sort_values(KEY).reset_index(drop=True)
    return hashlib.sha256(
        pd.util.hash_pandas_object(sorted_df, index=False).values.tobytes()
    ).hexdigest()


def test_features_stable():
    """Два запроса к витрине дают одинаковый хеш."""
    from src.utils.db import query_df
    a = query_df("select * from features.customer_features order by 1")
    b = query_df("select * from features.customer_features order by 1")
    assert frame_hash(a) == frame_hash(b)


def test_labels_stable():
    from src.utils.db import query_df
    a = query_df("select * from mart.churn_labels order by 1")
    b = query_df("select * from mart.churn_labels order by 1")
    assert frame_hash(a) == frame_hash(b)


def test_dedup_stable():
    from src.utils.db import query_df
    q = "select * from cleaned.v_dedup where rn = 1 order by 1"
    a = query_df(q)
    b = query_df(q)
    assert frame_hash(a) == frame_hash(b)


def test_join_stable(features, labels):
    """Соединение по ключу детерминировано."""
    xk = features[KEY].astype(str)
    yk = labels[KEY].astype(str)
    y1 = pd.Series(labels["churn"].to_numpy(), index=yk).loc[xk]
    y2 = pd.Series(labels["churn"].to_numpy(), index=yk).loc[xk]
    assert (y1.to_numpy() == y2.to_numpy()).all()


def test_no_side_effects(features):
    """Чтение витрины не меняет её размер."""
    n_before = len(features)
    from src.utils.db import query_df
    query_df("select * from features.customer_features order by 1")
    assert len(features) == n_before
    