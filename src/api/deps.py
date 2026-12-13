"""Зависимости API: онлайн-хранилище и шина событий.

Если база недоступна, хранилище не подменяется на память: эндпоинт
вернёт 503. Иначе сервис в проде тихо работал бы с пустым хранилищем
и отдавал выдуманные признаки.
"""
from __future__ import annotations

from src.feature_store.bus import InMemoryBus, make_bus
from src.feature_store.store import OnlineStore


from sqlalchemy import create_engine, text

TOPIC = "customer.events"
GROUP = "feature-store-api"

_store: OnlineStore | None = None
_bus: InMemoryBus | None = None


def get_store() -> OnlineStore | None:
    global _store
    if _store is not None:
        return _store
    try:
        from src.feature_store.store import PostgresOnlineStore

        _store = PostgresOnlineStore()
    except Exception:
        return None
    return _store


def get_bus():
    """Шина: Kafka, если задан адрес брокера, иначе в памяти.

    Выбор делается один раз на процесс. Потребитель вызывается
    синхронно из запроса ради наблюдаемости: иначе эффект события не
    виден в том же ответе. При брокере позиция подтверждается им.
    """
    global _bus
    if _bus is None:
        _bus = make_bus()
    return _bus


_probe = None
_url: str | None = None


def _dsn() -> str:
    """URL подключения с настоящим паролем.

    str(URL) скрывает пароль: SQLAlchemy подставляет '***' намеренно,
    чтобы он не попал в логи. Для подключения нужен
    render_as_string(hide_password=False) — иначе драйвер получит
    литерал '***' и Postgres ответит authentication failed.

    Источник один — src.utils.db.get_engine(): .env содержит POSTGRES_*,
    а URL собирается там же, где им пользуется хранилище.
    """
    global _url
    if _url is not None:
        return _url
    try:
        from src.utils import db as dbmod
        url = dbmod.get_engine().url
        _url = url.render_as_string(hide_password=False)
    except Exception:
        _url = ""
    return _url


def check_database(timeout: int = 2) -> tuple[bool, str]:
    """Проверка соединения с базой для /health и /health/ready.

    Отдельный движок с одним соединением и connect_timeout: readiness-проба
    не должна ни занимать соединение из пула приложения, ни ждать TCP-таймаут
    операционной системы. client_encoding повторён, иначе русские сообщения
    libpq снова дадут UnicodeDecodeError (см. db._safe_msg).
    """
    global _probe
    if _probe is None:
        dsn = _dsn()
        if not dsn:
            return False, "URL подключения не собран"
        try:
            _probe = create_engine(
                dsn,
                pool_size=1, max_overflow=0, pool_pre_ping=True,
                connect_args={"connect_timeout": timeout,
                              "client_encoding": "utf8"},
            )
        except Exception:
            _probe = None
            return False, "движок не создан"
    try:
        with _probe.connect() as conn:
            conn.execute(text("select 1"))
        return True, "ok"
    except Exception:
        _probe = None          # следующий вызов соберёт заново
        return False, "нет соединения"

def reset() -> None:
    """Сбрасывает синглтоны. Нужно тестам, чтобы подмена не протекала."""
    global _store, _bus, _probe, _url
    _store = None
    _bus = None
    _probe = None
    _url = None
