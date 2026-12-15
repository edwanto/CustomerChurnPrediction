"""Тесты чтения сырого файла: приведение значений к тексту."""
from __future__ import annotations

import pytest

from src.data.load_raw import _to_text


def test_to_text_none():
    assert _to_text(None) is None


def test_to_text_nan():
    assert _to_text(float("nan")) is None


def test_to_text_int():
    assert _to_text(42) == "42"


def test_to_text_float_integral():
    assert _to_text(42.0) == "42"


def test_to_text_float_fractional():
    assert _to_text(42.5) == "42.5"


def test_to_text_str_stripped():
    assert _to_text("  hello  ") == "hello"


def test_to_text_empty_str():
    assert _to_text("") == ""


def test_to_text_bool():
    assert _to_text(True) == "True"