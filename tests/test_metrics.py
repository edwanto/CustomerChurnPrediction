"""Метрики на примерах с известным ответом."""
import numpy as np
import pytest

from src.utils.metrics import recall_at_precision


def test_perfect_ranking():
    """Идеальное ранжирование: recall = 1 при любом пороге."""
    y = np.array([1, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.2, 0.1])
    assert recall_at_precision(y, s, min_precision=0.70) == 1.0


def test_inverted_ranking():
    """Обратное ранжирование: precision не достигает 0.70 никогда."""
    y = np.array([1, 1, 0, 0])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    assert recall_at_precision(y, s, min_precision=0.70) == 0.0


def test_known_threshold():
    """Все позитивы покрываются при precision >= 0.70.

    Порядок: 1, 1, 0, 1, 0, 0.
    Precision на префиксах 4 и ниже: 1.0, 1.0, 0.667, 0.750.
    На префиксе 4 recall = 1.0.
    """
    y = np.array([1, 1, 0, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    assert recall_at_precision(y, s, min_precision=0.70) == pytest.approx(1.0)

def test_precision_cuts_recall():
    """Ограничение по точности режет recall: ответ строго между 0 и 1.

    Порядок: 1, 0, 0, 1, 1, 0, 0, 0, 0, 0 — три позитива, семь негативов.
    Precision: 1.0, 0.5, 0.333, 0.5, 0.6, ...
    Порог 0.70 проходит только на префиксе 1.
    Максимальный recall = 1/3.
    """
    y = np.array([1, 0, 0, 1, 1, 0, 0, 0, 0, 0])
    s = np.linspace(1.0, 0.1, 10)
    assert recall_at_precision(y, s, min_precision=0.70) == pytest.approx(1 / 3)


def test_all_negative():
    """Нет позитивов — метрика не определена, возвращается 0."""
    y = np.zeros(10)
    s = np.linspace(0, 1, 10)
    assert recall_at_precision(y, s) == 0.0


def test_all_positive():
    """Все позитивы — recall = 1 при любом пороге."""
    y = np.ones(10)
    s = np.linspace(0, 1, 10)
    assert recall_at_precision(y, s, min_precision=0.70) == 1.0


def test_ties():
    """Одинаковые оценки не ломают сортировку."""
    y = np.array([1, 0, 1, 0])
    s = np.array([0.5, 0.5, 0.5, 0.5])
    result = recall_at_precision(y, s, min_precision=0.70)
    assert 0.0 <= result <= 1.0


def test_monotone_in_threshold():
    """Чем выше требуемая точность, тем ниже recall."""
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, 1000)
    s = rng.random(1000) + 0.3 * y
    r1 = recall_at_precision(y, s, min_precision=0.50)
    r2 = recall_at_precision(y, s, min_precision=0.70)
    r3 = recall_at_precision(y, s, min_precision=0.90)
    assert r1 >= r2 >= r3


def test_precision_cuts_recall():
    """Ограничение по точности режет recall: ответ строго между 0 и 1.

    Порядок: 1, 0, 0, 1, 1, 0, 0, 0, 0, 0 — три позитива, семь негативов.
    Precision: 1.0, 0.5, 0.333, 0.5, 0.6, ...
    Порог 0.70 проходит только на префиксе 1.
    Максимальный recall = 1/3.
    """
    y = np.array([1, 0, 0, 1, 1, 0, 0, 0, 0, 0])
    s = np.linspace(1.0, 0.1, 10)
    assert recall_at_precision(y, s, min_precision=0.70) == pytest.approx(1 / 3)
