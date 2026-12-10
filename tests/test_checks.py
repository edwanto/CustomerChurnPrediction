"""Тесты на src/utils/checks.py.

Покрывают то, чего не видно по результату в базе: компараторы _eq и _between,
структуру CHECKS, запись в cleaned.quality_checks и вывод таблицы.

Ни одного обращения к Postgres: движок подменяется заглушкой.
"""
from __future__ import annotations

import hashlib
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from src.utils.checks import (
    CHECKS,
    _between,
    _eq,
    print_checks,
    run_checks,
    sha256_file,
)

# Полный хеш из аудита (в CHECKS он показан сокращённо и обрезается для печати).
FULL_HASH = (
    "db70f1e34bc5326887ea3fb3d2a0854e"
    "82c577d55ef3a76fdfb25328631bd44d"
)

SHA_EMPTY = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
SHA_ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


# --- компараторы ---------------------------------------------------------

def test_eq_compares_as_text():
    assert _eq("5630")(5630) is True
    assert _eq("5630")("5630") is True
    assert _eq("0.1657")(Decimal("0.1657")) is True


def test_eq_is_not_numeric_comparison():
    """'0' != '0.0': сравнение строк, а не чисел."""
    assert _eq("0")(0.0) is False
    assert _eq("0.0")(0) is False
    assert _eq("1.0")(1) is False


def test_eq_rejects_none_and_garbage():
    assert _eq("0")(None) is False
    assert _eq("0")("abc") is False


def test_between_is_inclusive():
    f = _between(0.45, 0.60)
    assert f(0.45) is True
    assert f(0.60) is True
    assert f(0.525) is True
    assert f(0.4499) is False
    assert f(0.6001) is False


def test_between_accepts_strings():
    f = _between(0, 10)
    assert f("5") is True
    assert f("10") is True
    assert f(Decimal("0")) is True
    assert f("10.5") is False


def test_between_raises_on_unparseable():
    with pytest.raises(TypeError):
        _between(0, 1)(None)
    with pytest.raises(ValueError):
        _between(0, 1)("abc")


# --- хеш файла -----------------------------------------------------------

def test_sha256_matches_known_vectors(tmp_path: Path):
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    assert sha256_file(empty) == SHA_EMPTY

    abc = tmp_path / "abc.bin"
    abc.write_bytes(b"abc")
    assert sha256_file(abc) == SHA_ABC


def test_sha256_reads_whole_file_with_small_chunk(tmp_path: Path):
    """chunk=1 проходит цикл по каждому байту — результат тот же."""
    path = tmp_path / "abc.bin"
    path.write_bytes(b"abc")
    assert sha256_file(path, chunk=1) == SHA_ABC
    assert sha256_file(path, chunk=2) == SHA_ABC


def test_sha256_matches_hashlib_on_random_bytes(tmp_path: Path):
    data = bytes(range(256)) * 50          # 12 800 байт
    path = tmp_path / "blob.bin"
    path.write_bytes(data)
    assert sha256_file(path, chunk=97) == hashlib.sha256(data).hexdigest()


# --- структура CHECKS ----------------------------------------------------

def test_checks_count_and_shape():
    assert len(CHECKS) == 24
    for item in CHECKS:
        assert isinstance(item, tuple) and len(item) == 5
        cid, name, sql, expected, test = item
        assert isinstance(cid, str) and cid.startswith("C")
        assert isinstance(name, str) and name
        assert isinstance(sql, str) and sql
        assert isinstance(expected, str) and expected
        assert callable(test)


def test_check_ids_are_unique():
    ids = [c[0] for c in CHECKS]
    assert len(ids) == len(set(ids))


def test_every_check_is_a_single_select():
    """run_checks вызывает .scalar(): DDL или INSERT сломали бы прогон."""
    for cid, _name, sql, _exp, _test in CHECKS:
        assert sql.strip().lower().startswith("select"), cid


def test_eq_checks_accept_their_own_expected_value():
    """Для проверок _eq ожидание — то же значение, что придёт из базы.

    C02 сравнивает сокращённую строку с полным хешем, поэтому пропускается.
    """
    for cid, _name, _sql, expected, test in CHECKS:
        if cid == "C02" or ".." in expected:
            continue
        assert test(expected) is True, cid


def test_between_check_accepts_midpoint():
    for cid, _name, _sql, expected, test in CHECKS:
        if ".." not in expected or cid == "C02":
            continue
        lo, hi = (float(part) for part in expected.split(".."))
        assert test((lo + hi) / 2) is True, cid
        assert test(lo) is True, cid
        assert test(hi) is True, cid
        assert test(lo - 0.01) is False, cid


def test_c02_hash_comparator():
    """C02 сравнивает с полным хешем без учёта регистра."""
    comparator = dict((c[0], c[4]) for c in CHECKS)["C02"]
    assert comparator(FULL_HASH) is True
    assert comparator(FULL_HASH.upper()) is True
    assert comparator("deadbeef") is False
    assert comparator("нет загрузки") is False
    # в таблице хеш показан сокращённо
    shown = dict((c[0], c[3]) for c in CHECKS)["C02"]
    assert shown.startswith("db70f1e3") and shown.endswith("31bd44d")


# --- run_checks ----------------------------------------------------------

class _Result:
    def __init__(self, value):
        self._value = value

    def first(self):
        return None if self._value is None else (self._value,)

    def scalar(self):
        return self._value


class _Conn:
    def __init__(self, engine):
        self.engine = engine

    def execute(self, stmt, params=None):
        sql = str(stmt)
        self.engine.executed.append(sql)
        if "quality_checks" in sql:
            self.engine.written.append(params)
            return _Result(None)
        low = sql.lower()
        if "from raw.load_log" in low and "order by started_at desc" in low:
            return _Result(self.engine.load_id)
        if not self.engine.values:
            raise AssertionError("заглушка: значения кончились раньше проверок")
        return _Result(self.engine.values.pop(0))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Ctx:
    def __init__(self, engine):
        self.engine = engine

    def __enter__(self):
        return _Conn(self.engine)

    def __exit__(self, *exc):
        return False


class FakeEngine:
    """Минимальный движок: connect/begin и запись того, что было выполнено."""

    def __init__(self, load_id=None, values=None):
        self.load_id = load_id
        self.values = list(values) if values else []
        self.executed: list[str] = []
        self.written: list[dict] = []

    def connect(self):
        return _Ctx(self)

    def begin(self):
        return _Ctx(self)


def _good_values():
    """Значения, на которых все проверки проходят."""
    out = []
    for cid, _name, _sql, expected, _test in CHECKS:
        if cid == "C02":
            out.append(FULL_HASH)
        elif ".." in expected:
            lo, hi = (float(part) for part in expected.split(".."))
            out.append((lo + hi) / 2)
        else:
            out.append(expected)
    return out


def test_run_checks_all_green_without_load_id():
    engine = FakeEngine(load_id=None, values=_good_values())
    df = run_checks(engine=engine)

    assert len(df) == 24
    assert list(df.columns) == [
        "check_id", "check_name", "expected", "actual", "passed",
    ]
    assert df["passed"].all()
    assert engine.written == []          # без load_id в базу не пишем
    assert df.loc[0, "check_id"] == "C01"
    assert df.loc[0, "actual"] == "5630"  # actual всегда строка


def test_run_checks_writes_with_load_id():
    engine = FakeEngine(load_id="load-42", values=_good_values())
    run_checks(engine=engine)

    assert len(engine.written) == 24
    params = engine.written[0]
    assert params["lid"] == "load-42"
    assert params["cid"] == "C01"
    assert params["ps"] is True
    assert engine.written[-1]["cid"] == "C17"


def test_run_checks_reports_failure():
    values = _good_values()
    values[0] = 5631                     # C01 ждёт 5630
    engine = FakeEngine(load_id=None, values=values)
    df = run_checks(engine=engine)

    failed = df[~df["passed"]]
    assert len(failed) == 1
    assert failed.iloc[0]["check_id"] == "C01"
    assert failed.iloc[0]["actual"] == "5631"


def test_run_checks_uses_latest_load_id():
    engine = FakeEngine(load_id="load-7", values=_good_values())
    run_checks(engine=engine)
    assert any("order by started_at desc" in sql.lower()
               for sql in engine.executed)


# --- print_checks --------------------------------------------------------

def test_print_checks_all_green(capsys):
    df = pd.DataFrame({
        "check_id": ["C01", "C02"],
        "check_name": ["Строк в raw", "sha256 совпадает с аудитом"],
        "expected": ["5630", "db70f1e3..."],
        "actual": ["5630", "db70f1e3..."],
        "passed": [True, True],
    })
    print_checks(df)
    out = capsys.readouterr().out

    assert "ВСЁ ЗЕЛЁНОЕ" in out
    assert "Пройдено: 2 из 2" in out
    assert "ПРОВЕРИТЬ" not in out


def test_print_checks_discrepancy(capsys):
    df = pd.DataFrame({
        "check_id": ["C01"],
        "check_name": ["Строк в raw"],
        "expected": ["5630"],
        "actual": ["5631"],
        "passed": [False],
    })
    print_checks(df)
    out = capsys.readouterr().out

    assert "ЕСТЬ РАСХОЖДЕНИЯ" in out
    assert "ПРОВЕРИТЬ" in out
    assert "Пройдено: 0 из 1" in out


def test_print_checks_truncates_long_names(capsys):
    name = "Очень длинное название проверки, которое не влезает в колонку"
    df = pd.DataFrame({
        "check_id": ["C99"],
        "check_name": [name],
        "expected": ["1"],
        "actual": ["1"],
        "passed": [True],
    })
    print_checks(df)
    out = capsys.readouterr().out

    assert name[:34] in out
    assert name[34:] not in out


# --- сам двойник ---------------------------------------------------------

def test_fake_engine_distinguishes_queries():
    """Двойник обязан отличать запрос load_id от C02: оба содержат load_log."""
    engine = FakeEngine(load_id="load-9", values=[FULL_HASH])
    conn = _Conn(engine)

    assert conn.execute(
        "select load_id from raw.load_log order by started_at desc limit 1"
    ).first() == ("load-9",)

    assert conn.execute(
        "select coalesce(max(file_sha256), 'нет загрузки') from raw.load_log"
    ).scalar() == FULL_HASH
