"""Общие фикстуры. Тесты читают существующую БД, ничего не пишут."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

KEY = "customer_id"


@pytest.fixture(scope="session")
def features():
    from src.utils.db import query_df
    return query_df("select * from features.customer_features order by 1")


@pytest.fixture(scope="session")
def labels():
    from src.utils.db import query_df
    return query_df("select * from mart.churn_labels order by 1")


@pytest.fixture(scope="session")
def dedup():
    from src.utils.db import query_df
    return query_df("select * from cleaned.v_dedup where rn = 1 order by 1")


@pytest.fixture(scope="session")
def sample(dedup):
    """Малый срез для быстрых тестов: 200 строк, оба класса гарантированы."""
    n = min(200, len(dedup))
    if "churn" in dedup.columns:
        return (dedup.groupby("churn", group_keys=False)
                .apply(lambda g: g.head(max(1, n * len(g) // len(dedup))))
                .reset_index(drop=True))
    return dedup.sample(n=n, random_state=42).reset_index(drop=True)


@pytest.fixture(scope="session")
def dedup_raw():
    from src.utils.db import query_df
    return query_df("select * from cleaned.v_dedup order by 1")
