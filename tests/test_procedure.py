"""Тесты процедуры оценки: разбиение на группы и сборка артефакта."""
from __future__ import annotations

import numpy as np
import pytest

from src.procedure import group_splits, hgb, score_matrix_vector


def _data(n_groups: int = 40, per_group: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_groups), per_group)
    X = rng.normal(size=(len(groups), 5))
    y = (X[:, 0] + rng.normal(scale=0.3, size=len(groups)) > 0).astype(int)
    return X, y, groups


def test_group_splits_returns_requested_folds():
    X, y, groups = _data()
    splits = group_splits(X, y, groups, folds=5, seed=7)
    assert len(splits) == 5


def test_group_splits_keeps_groups_whole():
    """Копии одного клиента не должны попасть в обе части."""
    X, y, groups = _data()
    for train_idx, test_idx in group_splits(X, y, groups, folds=5, seed=7):
        assert not set(groups[train_idx]) & set(groups[test_idx])


def test_group_splits_covers_all_rows():
    X, y, groups = _data()
    seen = np.zeros(len(groups), dtype=int)
    for _, test_idx in group_splits(X, y, groups, folds=5, seed=7):
        seen[test_idx] += 1
    assert (seen == 1).all()


def test_group_splits_deterministic():
    X, y, groups = _data()
    a = group_splits(X, y, groups, folds=4, seed=11)
    b = group_splits(X, y, groups, folds=4, seed=11)
    for (tr_a, te_a), (tr_b, te_b) in zip(a, b):
        assert np.array_equal(tr_a, tr_b)
        assert np.array_equal(te_a, te_b)


def test_hgb_returns_estimator_with_params():
    model = hgb({"max_iter": 10, "learning_rate": 0.1})
    assert model.max_iter == 10
    assert model.learning_rate == pytest.approx(0.1)


def test_hgb_default_params():
    model = hgb()
    assert model.max_iter > 0


def test_score_matrix_vector_shape():
    X, y, groups = _data()
    models = []
    for seed in (0, 1, 2):
        m = hgb({"max_iter": 20 + seed})
        m.fit(X, y)
        models.append(m)
    vector = score_matrix_vector(models, X)
    assert vector.shape == (len(X),)
    assert np.isfinite(vector).all()


def test_score_matrix_vector_probabilities():
    X, y, groups = _data()
    m = hgb({"max_iter": 20})
    m.fit(X, y)
    matrix = score_matrix_vector([m], X)
    assert (matrix >= 0).all() and (matrix <= 1).all()