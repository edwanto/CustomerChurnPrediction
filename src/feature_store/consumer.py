"""Потребитель потока: событие -> состояние -> онлайн-хранилище."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from src.feature_store.events import parse_event
from src.feature_store.state import CustomerState, apply_event, to_features


@dataclass
class RunResult:
    applied: int = 0
    skipped_future: int = 0
    rejected: list[str] = field(default_factory=list)
    touched: set[int] = field(default_factory=set)

    def summary(self) -> str:
        return (f"применено {self.applied}, отброшено по времени "
                f"{self.skipped_future}, отклонено {len(self.rejected)}, "
                f"клиентов {len(self.touched)}")


def run_once(bus, store, topic: str, group: str, limit: int = 100,
             as_of: date | None = None) -> RunResult:
    """Забирает пачку событий и применяет её.

    Событие с датой позже as_of не применяется: иначе признаки получили бы
    данные из будущего относительно даты расчёта.
    """
    as_of = as_of or date.today()
    result = RunResult()
    states: dict[int, CustomerState] = {}

    for message in bus.consume(topic, group, limit):
        try:
            event = parse_event(message.value)
        except Exception as exc:
            result.rejected.append(f"offset {message.offset}: {exc}")
            continue

        if event.event_time.date() > as_of:
            result.skipped_future += 1
            continue

        key = event.customer_id
        if key not in states:
            stored = store.get(key)
            states[key] = (CustomerState.from_dict(stored["state"])
                           if stored else CustomerState(customer_id=key))

        state = apply_event(states[key], event)
        store.upsert(key, to_features(state, as_of), state.to_dict(), as_of)
        result.applied += 1
        result.touched.add(key)

    return result
