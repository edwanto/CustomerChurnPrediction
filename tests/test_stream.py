"""Шина и потребитель потока."""
from datetime import date

import pytest

from src.feature_store.bus import InMemoryBus
from src.feature_store.consumer import run_once
from src.feature_store.replay import events_from_row
from src.feature_store.state import CustomerState, to_features

ANCHOR = date(2024, 1, 1)
TOPIC = "customer.events"
GROUP = "feature-store"


def _bus_with(frame, anchor=ANCHOR):
    bus = InMemoryBus()
    published = 0
    for _, row in frame.iterrows():
        published += bus.publish_many(TOPIC, events_from_row(row, anchor))
    return bus, published


def test_stream_reproduces_store(features):
    """Поток целиком через потребитель даёт витрину."""
    from src.feature_store.store import MemoryOnlineStore

    frame = features.head(50)
    bus, published = _bus_with(frame)
    assert published > len(frame)

    store = MemoryOnlineStore()
    result = run_once(bus, store, TOPIC, GROUP, limit=100_000, as_of=ANCHOR)
    assert result.applied == published
    assert result.rejected == []
    assert result.skipped_future == 0
    assert len(result.touched) == len(frame)

    columns = list(to_features(CustomerState(customer_id=0), ANCHOR))
    for index in range(len(frame)):
        row = frame.iloc[index]
        entity = store.get(int(row["customer_id"]))
        assert entity is not None
        for column in columns:
            if column in ("flag_tenure_new",):
                continue
            if isinstance(row[column], bool):
                assert bool(entity["features"][column]) == bool(row[column]), (
                    f"{column} у {row['customer_id']}")
            else:
                assert entity["features"][column] == pytest.approx(
                    float(row[column]), abs=0.011), column


def test_future_events_are_ignored():
    """Событие позже даты расчёта не применяется.

    Раньше здесь проигрывались события, построенные от будущей даты, —
    и часть из них оказывалась в прошлом относительно as_of. Тест
    проверял не то, что заявлено. Теперь событие задаётся явно.
    """
    from src.feature_store.store import MemoryOnlineStore

    bus = InMemoryBus()
    bus.publish(TOPIC, {
        "type": "order_placed", "customer_id": 1,
        "event_time": "2024-03-01T10:00:00",
        "payment_mode": "upi", "category": "grocery",
    })
    bus.publish(TOPIC, {
        "type": "order_placed", "customer_id": 2,
        "event_time": "2023-12-01T10:00:00",
        "payment_mode": "upi", "category": "grocery",
    })

    store = MemoryOnlineStore()
    result = run_once(bus, store, TOPIC, GROUP, as_of=ANCHOR)

    assert result.skipped_future == 1
    assert result.applied == 1
    assert store.get(1) is None
    assert store.get(2) is not None


def test_unknown_event_rejected(features):
    from src.feature_store.store import MemoryOnlineStore

    bus = InMemoryBus()
    bus.publish(TOPIC, {"type": "made_up", "customer_id": 1,
                        "event_time": "2023-12-01T10:00:00"})
    store = MemoryOnlineStore()
    result = run_once(bus, store, TOPIC, GROUP, as_of=ANCHOR)
    assert result.applied == 0
    assert len(result.rejected) == 1


def test_consumer_resumes_from_offset(features):
    from src.feature_store.store import MemoryOnlineStore

    bus = InMemoryBus()
    bus.publish_many(TOPIC, events_from_row(features.iloc[0], ANCHOR))
    store = MemoryOnlineStore()

    first = run_once(bus, store, TOPIC, GROUP, limit=2, as_of=ANCHOR)
    second = run_once(bus, store, TOPIC, GROUP, limit=100, as_of=ANCHOR)
    assert first.applied == 2
    assert second.applied > 0
    assert bus.lag(TOPIC, GROUP) == 0
