"""Батч-загрузка витрины в онлайн-хранилище и пересчёт на дату.

Дата расчёта — параметр, а не константа: в датасете нет временных меток,
поэтому момент снимка задаётся снаружи и хранится в каждой строке.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date

import pandas as pd

from src.feature_store.replay import state_from_row
from src.feature_store.state import CustomerState, to_features
from src.feature_store.store import (
    MemoryOnlineStore, OnlineStore, PostgresOnlineStore,
)

# Дата снимка партии. В данных её нет; выбрана один раз и используется
# повсюду, чтобы загрузка и проверка говорили об одном моменте.
DEFAULT_ANCHOR = date(2024, 1, 1)


@dataclass
class LoadResult:
    rows: int
    stored: int
    anchor: str
    with_state: int

    def summary(self) -> str:
        return (f"загружено {self.stored} из {self.rows} строк, "
                f"состояний {self.with_state}, дата расчёта {self.anchor}")


def entities_from_features(frame: pd.DataFrame, anchor: date) -> list[dict]:
    """Строки витрины -> сущности хранилища: признаки и состояние."""
    entities: list[dict] = []
    for _, row in frame.iterrows():
        state = state_from_row(row, anchor)
        entities.append({
            "customer_id": int(row["customer_id"]),
            "features": to_features(state, anchor),
            "state": state.to_dict(),
        })
    return entities


def load_rows(frame: pd.DataFrame, store: OnlineStore,
              anchor: date = DEFAULT_ANCHOR) -> LoadResult:
    entities = entities_from_features(frame, anchor)
    if hasattr(store, "upsert_many"):
        store.upsert_many(entities, anchor)
    else:
        for entity in entities:
            store.upsert(entity["customer_id"], entity["features"],
                         entity["state"], anchor)
    with_state = sum(1 for e in entities if e["state"].get("registered"))
    return LoadResult(len(frame), len(entities), anchor.isoformat(), with_state)


def load_from_db(store: OnlineStore, anchor: date = DEFAULT_ANCHOR,
                 limit: int | None = None) -> LoadResult:
    from src.utils.db import query_df

    query = "select * from features.customer_features order by customer_id"
    if limit:
        query += f" limit {int(limit)}"
    return load_rows(query_df(query), store, anchor)


def refresh_customer(store: OnlineStore, customer_id: int,
                     as_of: date) -> bool:
    """Пересчитывает признаки одного клиента из сохранённого состояния.

    Это то, чего витрина не умеет: день с последнего заказа растёт сам,
    без пересборки всей партии.
    """
    entity = store.get(int(customer_id))
    if entity is None:
        return False
    state = CustomerState.from_dict(entity["state"])
    store.upsert(int(customer_id), to_features(state, as_of),
                 state.to_dict(), as_of)
    return True


def refresh(store: PostgresOnlineStore, as_of: date) -> int:
    """Пересчитывает все сущности на новую дату."""
    entities: list[dict] = []
    for item in store.iter_states():
        state = CustomerState.from_dict(item["state"])
        entities.append({
            "customer_id": item["customer_id"],
            "features": to_features(state, as_of),
            "state": state.to_dict(),
        })
    store.upsert_many(entities, as_of)
    return len(entities)


class UnknownCustomer(LookupError):
    """Клиента нет в онлайн-хранилище."""


class AsOfTooEarly(ValueError):
    """Запрошена дата раньше последнего события клиента.

    Состояние хранит итог, а не историю, поэтому признаки на более раннюю
    дату получить нельзя. Молча вернуть невозможные значения (например,
    отрицательный day_since_last_order) было бы хуже отказа.
    """


@dataclass
class Resolved:
    customer_id: int
    as_of: date
    stored_as_of: date
    version: int
    features: dict

    @property
    def recomputed(self) -> bool:
        return self.as_of != self.stored_as_of


def resolve_features(store: OnlineStore, customer_id: int,
                     as_of: date | None = None) -> Resolved:
    """Признаки клиента на дату. Единственное место, где решается дата."""
    entity = store.get(int(customer_id))
    if entity is None:
        raise UnknownCustomer(str(customer_id))

    stored_as_of = date.fromisoformat(entity["as_of"])
    target = as_of or stored_as_of
    state = CustomerState.from_dict(entity["state"])

    boundary = state.last_event_date()
    if boundary is not None and target < boundary:
        raise AsOfTooEarly(
            f"{target.isoformat()} раньше последнего события клиента "
            f"({boundary.isoformat()}); хранилище не содержит истории")

    return Resolved(
        customer_id=int(customer_id),
        as_of=target,
        stored_as_of=stored_as_of,
        version=int(entity["version"]),
        features=to_features(state, target),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Загрузка витрины в Feature Store")
    parser.add_argument("--anchor", default=DEFAULT_ANCHOR.isoformat(),
                        help="дата расчёта, YYYY-MM-DD")
    parser.add_argument("--limit", type=int, default=None,
                        help="ограничить число строк (для отладки)")
    args = parser.parse_args()

    store = PostgresOnlineStore()
    result = load_from_db(store, date.fromisoformat(args.anchor), args.limit)
    print(result.summary())
    print(f"в хранилище: {store.count()}")


class UnknownCustomer(LookupError):
    """Клиента нет в онлайн-хранилище."""


class AsOfTooEarly(ValueError):
    """Запрошена дата раньше последнего события клиента.

    Состояние хранит итог, а не историю, поэтому признаки на более раннюю
    дату получить нельзя. Молча вернуть невозможные значения (например,
    отрицательный day_since_last_order) было бы хуже отказа.
    """


@dataclass
class Resolved:
    customer_id: int
    as_of: date
    stored_as_of: date
    version: int
    features: dict

    @property
    def recomputed(self) -> bool:
        return self.as_of != self.stored_as_of


def resolve_features(store: OnlineStore, customer_id: int,
                     as_of: date | None = None) -> Resolved:
    """Признаки клиента на дату. Единственное место, где решается дата."""
    entity = store.get(int(customer_id))
    if entity is None:
        raise UnknownCustomer(str(customer_id))

    stored_as_of = date.fromisoformat(entity["as_of"])
    target = as_of or stored_as_of
    state = CustomerState.from_dict(entity["state"])

    boundary = state.last_event_date()
    if boundary is not None and target < boundary:
        raise AsOfTooEarly(
            f"{target.isoformat()} раньше последнего события клиента "
            f"({boundary.isoformat()}); хранилище не содержит истории")

    return Resolved(
        customer_id=int(customer_id),
        as_of=target,
        stored_as_of=stored_as_of,
        version=int(entity["version"]),
        features=to_features(state, target),
    )


if __name__ == "__main__":
    main()
