"""Подключение к PostgreSQL.

Устойчиво к трём вещам, которые ломают соединение на Windows:
  1. .env в UTF-16, cp1251 или с BOM;
  2. неразрывные пробелы в значениях после копирования из браузера;
  3. русскоязычные сообщения libpq в системной кодировке.
"""
import os
from pathlib import Path

import pandas as pd
from dotenv import dotenv_values
from sqlalchemy import URL, create_engine, text

from src.utils.config import ROOT

_ENV = ROOT / '.env'



# символы, которые попадают в .env при копировании и не видны глазом
_JUNK = ('\ufeff', '\xa0', '\u200b', '\u2007', '\u202f')


def _clean(value, default=''):
    """Убирает BOM, неразрывные пробелы, кавычки и края."""
    if value is None:
        return default
    s = str(value)
    for ch in _JUNK:
        s = s.replace(ch, '')
    s = s.strip().strip('"').strip("'").strip()
    return s or default


def _read_env():
    """Параметры подключения: .env плюс окружение процесса.

    Окружение процесса главнее файла: в контейнере .env не копируется,
    а compose передаёт POSTGRES_* переменными. Локально переменных
    процесса нет, и работает .env — поведение не меняется.
    """
    env: dict[str, str] = {}
    if _ENV.exists():
        for enc in ('utf-8-sig', 'utf-8', 'cp1251', 'cp1252'):
            try:
                env.update({k: v for k, v in dotenv_values(_ENV, encoding=enc).items()
                            if v is not None})
                break
            except (UnicodeDecodeError, UnicodeError):
                continue
    for key in ('POSTGRES_USER', 'POSTGRES_PASSWORD', 'POSTGRES_HOST',
                'POSTGRES_PORT', 'POSTGRES_DB', 'POSTGRES_HOSTNAME'):
        value = os.environ.get(key)
        if value:
            env[key] = value
    if env.get('POSTGRES_HOSTNAME'):
        env.setdefault('POSTGRES_HOST', env['POSTGRES_HOSTNAME'])
        if not os.environ.get('POSTGRES_HOST'):
            env['POSTGRES_HOST'] = env['POSTGRES_HOSTNAME']
    return env


def get_engine(echo=False):
    """Движок из .env; значения очищены, кодировка клиента задана явно."""
    env = _read_env()

    user = _clean(env.get('POSTGRES_USER'), 'churn')
    pwd = _clean(env.get('POSTGRES_PASSWORD'), 'churn_local')
    host = _clean(env.get('POSTGRES_HOST'), 'localhost')
    port = int(_clean(env.get('POSTGRES_PORT'), '5432'))
    db = _clean(env.get('POSTGRES_DB'), 'churn')

    url = URL.create(
        'postgresql+psycopg2',
        username=user, password=pwd, host=host, port=port, database=db,
    )
    return create_engine(
        url, echo=echo, future=True,
        pool_pre_ping=True,                      
        connect_args={'client_encoding': 'utf8'},
    )


def check_connection(engine=None):
    """Проверка до первого запроса. Возвращает (ok, сообщение)."""
    from sqlalchemy.exc import OperationalError, DBAPIError

    eng = engine or get_engine()
    try:
        with eng.connect() as conn:
            conn.execute(text('select 1'))
        return True, 'соединение установлено'
    except UnicodeDecodeError as exc:
        return False, ('сообщение драйвера не декодировалось: %r. '
                       'Проверьте, что контейнер запущен: docker compose ps' % (exc,))
    except OperationalError as exc:
        return False, 'операционная ошибка: %s' % _safe_msg(exc)
    except DBAPIError as exc:
        return False, 'ошибка драйвера: %s' % _safe_msg(exc)


def _safe_msg(exc):
    """str(exc) сам может бросить UnicodeDecodeError — берём сырые байты."""
    try:
        return str(exc)
    except UnicodeDecodeError:
        orig = getattr(exc, 'orig', None)
        if orig is not None and orig.args:
            raw = orig.args[0]
            if isinstance(raw, bytes):
                return raw.decode('cp1251', errors='replace')
            return repr(raw)
        return repr(exc)


def run_statements(statements, engine=None):
    """Выполняет SQL-инструкции по одной в одной транзакции."""
    eng = engine or get_engine()
    with eng.begin() as conn:
        for stmt in statements:
            conn.exec_driver_sql(stmt)
    return len(statements)


def query_df(sql, engine=None, params=None):
    """SELECT → DataFrame."""
    eng = engine or get_engine()
    with eng.connect() as conn:
        return pd.read_sql(text(sql), conn, params=params)


def scalar(sql, engine=None, params=None):
    """Первое значение первой строки."""
    eng = engine or get_engine()
    with eng.connect() as conn:
        return conn.execute(text(sql), params or {}).scalar()


def run_sql_file(path, engine=None):
    """Выполняет .sql-файл целиком."""
    sql = Path(path).read_text(encoding='utf-8')
    eng = engine or get_engine()
    raw = eng.raw_connection()
    try:
        with raw.cursor() as cur:
            cur.execute(sql)
        raw.commit()
    finally:
        raw.close()