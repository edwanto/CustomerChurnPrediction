# -*- coding: utf-8 -*-
"""Контракт шины: адаптер и шина в памяти совпадают."""
def test_bus_contract_is_shared():
    """KafkaBus и InMemoryBus отвечают на один набор методов.

    Проверяется без брокера: сравнивается наличие методов, а не сеть.
    Смысл — адаптер не должен расходиться с шиной в памяти по контракту.
    """
    from src.feature_store.bus import InMemoryBus, KafkaBus

    required = ("publish", "publish_many", "consume", "commit_position", "lag")
    for name in required:
        assert hasattr(InMemoryBus, name), f"InMemoryBus: нет {name}"
        assert hasattr(KafkaBus, name), f"KafkaBus: нет {name}"


def test_make_bus_falls_back_without_broker(monkeypatch):
    """Без адреса брокера выбирается шина в памяти, а не исключение."""
    from src.feature_store import bus as bus_module

    monkeypatch.delenv("KAFKA_BOOTSTRAP", raising=False)
    monkeypatch.delenv("KAFKA_BOOTSTRAP_SERVERS", raising=False)
    assert isinstance(bus_module.make_bus(), bus_module.InMemoryBus)


def test_message_carries_partition():
    """Message несёт партицию: без неё адаптер к брокеру несовместим."""
    from dataclasses import fields
    from src.feature_store.bus import Message

    assert "partition" in {f.name for f in fields(Message)}
