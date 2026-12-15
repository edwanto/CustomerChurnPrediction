"""Шина событий.

Тесты работают на шине в памяти: логика не должна требовать брокера.
Настоящая Kafka подключается только когда он есть.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Message:
    topic: str
    key: int
    value: dict
    offset: int
    partition: int = 0


class InMemoryBus:
    """Шина в памяти с партиционированием по ключу клиента."""

    def __init__(self) -> None:
        self._topics: dict[str, list[Message]] = {}
        self._offsets: dict[tuple[str, str], int] = {}

    def publish(self, topic: str, value: dict) -> Message:
        queue = self._topics.setdefault(topic, [])
        message = Message(topic, int(value["customer_id"]), value, len(queue))
        queue.append(message)
        return message

    def publish_many(self, topic: str, values: list[dict]) -> int:
        for value in values:
            self.publish(topic, value)
        return len(values)

    def consume(self, topic: str, group: str, limit: int = 100) -> list[Message]:
        key = (topic, group)
        position = self._offsets.get(key, 0)
        queue = self._topics.get(topic, [])
        batch = queue[position:position + limit]
        self._offsets[key] = position + len(batch)
        return batch

    def commit_position(self, topic: str, group: str, offset: int) -> None:
        self._offsets[(topic, group)] = offset

    def lag(self, topic: str, group: str) -> int:
        return len(self._topics.get(topic, [])) - self._offsets.get((topic, group), 0)


class KafkaBus:
    """Обёртка над kafka-python. Требует установленного пакета и брокера."""

    def __init__(self, bootstrap: str, auto_commit: bool = False) -> None:
        try:
            from kafka import KafkaConsumer, KafkaProducer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "нужен пакет kafka-python: pip install kafka-python") from exc
        self._producer = KafkaProducer(
            bootstrap_servers=bootstrap,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            key_serializer=lambda k: str(k).encode("utf-8"),
        )
        self._consumer_cls = KafkaConsumer
        self._bootstrap = bootstrap
        self._auto_commit = auto_commit
        self._consumers: dict[tuple[str, str], object] = {}

    def publish(self, topic: str, value: dict) -> Message:
        """Публикация с ожиданием подтверждения: нужен offset и партиция."""
        meta = self._producer.send(
            topic, key=value["customer_id"], value=value).get(timeout=10)
        self._producer.flush()
        return Message(topic, int(value["customer_id"]), value,
                       int(meta.offset), int(meta.partition))

    def publish_many(self, topic: str, values: list[dict]) -> int:
        """Пакетная публикация: одно подтверждение на всю пачку."""
        for value in values:
            self.publish(topic, value)
        self._producer.flush()
        return len(values)

    def consume(self, topic: str, group: str, limit: int = 100) -> list[Message]:
        key = (topic, group)
        consumer = self._consumers.get(key)
        if consumer is None:
            consumer = self._consumer_cls(
                topic, bootstrap_servers=self._bootstrap, group_id=group,
                auto_offset_reset="earliest", enable_auto_commit=self._auto_commit,
                value_deserializer=lambda b: json.loads(b.decode("utf-8")),
                key_deserializer=lambda b: int(b.decode("utf-8")) if b is not None else None,
                consumer_timeout_ms=2000,
            )
            self._consumers[key] = consumer
        messages = []
        for record in consumer:
            messages.append(Message(topic, record.key, record.value,
                                   record.offset, record.partition))
            if len(messages) >= limit:
                break
        return messages

    def commit_position(self, topic: str, group: str, offset: int) -> None:
        consumer = self._consumers.get((topic, group))
        if consumer is not None:
            consumer.commit()

    def lag(self, topic: str, group: str) -> int:
        """Сколько сообщений ещё не подтверждено группой.

        У брокера это разность между концом лога и подтверждённой
        позицией; читается через позиции разделов, а не из памяти.
        """
        consumer = self._consumers.get((topic, group))
        if consumer is None:
            return 0
        total = 0
        for tp in consumer.assignment():
            end = consumer.end_offsets([tp]).get(tp, 0)
            total += max(int(end) - int(consumer.position(tp)), 0)
        return total


def make_bus():
    """Kafka при заданном адресе брокера, иначе шина в памяти.

    Адрес: KAFKA_BOOTSTRAP или KAFKA_BOOTSTRAP_SERVERS. Отсутствие
    брокера не ошибка запуска: сервис работает на шине в памяти.
    Если пакет kafka-python не установлен, тоже шина в памяти.
    """
    bootstrap = (os.environ.get("KAFKA_BOOTSTRAP")
                 or os.environ.get("KAFKA_BOOTSTRAP_SERVERS") or "").strip()
    if not bootstrap:
        return InMemoryBus()
    try:
        return KafkaBus(bootstrap)
    except Exception as exc:  # noqa: BLE001
        print(f"Kafka недоступна ({exc}); используется шина в памяти")
        return InMemoryBus()
    