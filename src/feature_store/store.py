"""Онлайн-хранилище признаков.

Postgres вместо Redis: второго сервиса нет, а одна строка по первичному
ключу читается за миллисекунды. При росте до миллионов клиентов замена
на Redis — это замена одного класса, интерфейс не меняется.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timezone
from typing import Protocol

import pandas as pd

SCHEMA = "feature_store"
TABLE = "online_entity"

DDL = f"""
create schema if not exists {SCHEMA};
create table if not exists {SCHEMA}.{TABLE} (
    customer_id bigint primary key,
    features    jsonb       not null,
    state       jsonb       not null,
    as_of       timestamptz not null,
    version     integer     not null default 1
);
"""

UPSERT = f"""
insert into {SCHEMA}.{TABLE} (customer_id, features, state, as_of, version)
values (:customer_id, cast(:features as jsonb), cast(:state as jsonb),
        :as_of, 1)
on conflict (customer_id) do update set
    features = excluded.features,
    state    = excluded.state,
    as_of    = excluded.as_of,
    version  = {SCHEMA}.{TABLE}.version + 1
"""


class OnlineStore(Protocol):
    def upsert(self, customer_id: int, features: dict, state: dict,
               as_of: date | None = None) -> None: ...
    def get(self, customer_id: int) -> dict | None: ...
    def count(self) -> int: ...


class MemoryOnlineStore:
    """Хранилище в памяти: используется в тестах вместо Postgres."""

    def __init__(self) -> None:
        self._rows: dict[int, dict] = {}

    def upsert(self, customer_id, features, state, as_of=None) -> None:
        previous = self._rows.get(customer_id, {}).get("version", 0)
        self._rows[customer_id] = {
            "customer_id": customer_id,
            "features": dict(features),
            "state": dict(state),
            "as_of": (as_of or date.today()).isoformat(),
            "version": previous + 1,
        }

    def get(self, customer_id):
        row = self._rows.get(customer_id)
        return dict(row) if row else None

    def count(self) -> int:
        return len(self._rows)

    def upsert_many(self, entities: list[dict], as_of=None) -> int:
        for entity in entities:
            self.upsert(entity["customer_id"], entity["features"],
                        entity["state"], as_of)
        return len(entities)

    def iter_states(self) -> list[dict]:
        return [{"customer_id": row["customer_id"], "state": row["state"]}
                for row in self._rows.values()]


def _engine():
    """Движок SQLAlchemy из общего модуля доступа к базе."""
    from src.utils import db

    for attribute in ("engine", "_engine"):
        candidate = getattr(db, attribute, None)
        if candidate is not None and hasattr(candidate, "begin"):
            return candidate
    getter = getattr(db, "get_engine", None)
    if callable(getter):
        return getter()
    raise RuntimeError(
        "в src/utils/db.py не найден объект движка SQLAlchemy; "
        "поправьте функцию _engine в src/feature_store/store.py")


class PostgresOnlineStore:
    def __init__(self, create: bool = True) -> None:
        from sqlalchemy import text

        self.engine = _engine()
        self._text = text
        if create:
            with self.engine.begin() as connection:
                connection.execute(text(DDL))

    def upsert(self, customer_id, features, state, as_of=None) -> None:
        moment = datetime.combine(as_of, datetime.min.time()) if as_of else None
        with self.engine.begin() as connection:
            connection.execute(self._text(UPSERT), {
                "customer_id": int(customer_id),
                "features": json.dumps(features, ensure_ascii=False),
                "state": json.dumps(state, ensure_ascii=False),
                "as_of": (moment or datetime.now(timezone.utc)),
            })

    def get(self, customer_id):
        with self.engine.begin() as connection:
            row = connection.execute(
                self._text(
                    f"select customer_id, features, state, as_of, version "
                    f"from {SCHEMA}.{TABLE} where customer_id = :cid"),
                {"cid": int(customer_id)},
            ).first()
        if row is None:
            return None
        return {
            "customer_id": row[0],
            "features": row[1],
            "state": row[2],
            "as_of": row[3].date().isoformat() if hasattr(row[3], "date") else row[3],
            "version": row[4],
        }

    def upsert_many(self, entities: list[dict], as_of=None) -> int:
        """Пишет пачку одним executemany.

        Поштучная запись строила бы 5074 транзакции: на загрузке витрины
        это десятки секунд. Одна транзакция на всю пачку — доли секунды,
        и при падении в середине таблица не остаётся наполовину заполненной.
        """
        if not entities:
            return 0
        moment = datetime.combine(as_of, datetime.min.time()) if as_of else None
        stamp = moment or datetime.now(timezone.utc)
        payload = [{
            "customer_id": int(e["customer_id"]),
            "features": json.dumps(e["features"], ensure_ascii=False),
            "state": json.dumps(e["state"], ensure_ascii=False),
            "as_of": stamp,
        } for e in entities]
        with self.engine.begin() as connection:
            connection.execute(self._text(UPSERT), payload)
        return len(payload)

    def iter_states(self) -> list[dict]:
        with self.engine.begin() as connection:
            rows = connection.execute(self._text(
                f"select customer_id, state from {SCHEMA}.{TABLE} "
                f"order by customer_id")).all()
        return [{"customer_id": r[0], "state": r[1]} for r in rows]

    def clear(self) -> None:
        with self.engine.begin() as connection:
            connection.execute(self._text(f"truncate {SCHEMA}.{TABLE}"))    

    def count(self) -> int:
        with self.engine.begin() as connection:
            return int(connection.execute(
                self._text(f"select count(*) from {SCHEMA}.{TABLE}")).scalar_one())


    def load_frame(self, limit: int | None = None) -> pd.DataFrame:
        query = f"select customer_id, features from {SCHEMA}.{TABLE}"
        if limit:
            query += f" limit {int(limit)}"
        with self.engine.begin() as connection:
            rows = connection.execute(self._text(query)).all()
        if not rows:
            return pd.DataFrame()
        frame = pd.DataFrame([r[1] for r in rows])
        frame.insert(0, "customer_id", [r[0] for r in rows])
        return frame
    