# -*- coding: utf-8 -*-
"""Единое место для процедуры обучения и калибровки.

ЗАЧЕМ ЭТОТ ФАЙЛ
---------------
Одну и ту же схему реализовали трижды: tools/make_artifacts.py,
tools/verify_zone.py и скрипт, собиравший models/hgb_final.joblib.
Третья реализация разошлась с первыми двумя:

    make_artifacts        одна модель на фолд + изотонная калибровка
                          на внутренних ГРУППАХ копий;
    hgb_final.joblib      CalibratedClassifierCV(cv=5, ensemble='auto'),
                          то есть ПЯТЬ моделей и калибровщик, обученный
                          на СТРАТИФИЦИРОВАННЫХ фолдах, о копиях
                          не знающий.

Отсюда два вопроса, на которые не было ответа: «ваши 0.8209 — это про ту
модель, что в проде?» и «почему два маршрута сервиса дают разные баллы?».

Теперь обе процедуры живут здесь, и import гарантирует, что они не
разойдутся: расхождение станет ошибкой импорта, а не тихой разницей
в числах.

ДВЕ ПРОЦЕДУРЫ, И ОБЕ НУЖНЫ
--------------------------
fit_for_evaluation  — то, на чём получены ВСЕ числа в отчёте.
                      Одна модель на обучающий фолд, изотонная
                      калибровка на внутренних группах. Применяется
                      внутри внешнего группового CV: только так
                      получается честная внефолдовая оценка.

build_artifact      — то, что кладётся в прод.
                      Одна модель на ВСЕХ данных, один изотонный
                      калибровщик, обученный на внефолдовых баллах
                      внутренних групповых фолдов (ensemble=False).

Почему в артефакте ensemble=False, а не True. При True калиброванных
моделей пять, и predict_proba возвращает их среднее. Среднее пяти
слабее одной модели на всех данных и, главное, это уже другая
процедура — её числа не сопоставимы с CV. При False процедура
совпадает с той, что проверяется в CV: одна модель, один калибровщик.

ОГОВОРКА, КОТОРУЮ НАДО ЗНАТЬ
----------------------------
При ensemble=False калибровщик обучается на внефолдовых баллах моделей,
обученных на 80 % данных, а применяется к модели, обученной на 100 %.
Распределения баллов у них немного разные, поэтому калибровка чуть
смещена. Это цена за совпадение процедуры с CV. Обратная сторона
(ensemble=True) — усреднение пяти моделей, то есть возврат к проблеме.

Brier при этом остаётся приемлемым: 0.0659 против 0.1495 у постоянного
прогноза на процедуре fit_for_evaluation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_PARAMS = {
    "min_samples_leaf": 20,
    "max_leaf_nodes": 63,
    "max_iter": 800,
    "learning_rate": 0.05,
    "l2_regularization": 0.0,
}


def hgb(params: dict | None = None):
    """Модель с фиксированным random_state и без внутреннего сплита.

    early_stopping=False обязателен: при True sklearn отрезает
    validation_fraction от обучающего фолда, и число обученных строк
    перестаёт быть предсказуемым.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)
    return HistGradientBoostingClassifier(**p, random_state=42,
                                          early_stopping=False)


def group_splits(X, y, groups, folds: int, seed: int) -> list:
    """Сплиты по цепочкам копий: копия не попадает в тест без своей пары."""
    from sklearn.model_selection import StratifiedGroupKFold

    k = max(2, min(folds, len(np.unique(groups))))
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(cv.split(X, y, groups))


def fit_for_evaluation(X_tr, y_tr, g_tr, params=None, inner: int = 3,
                       seed: int = 42):
    """Модель + изотонная калибровка на внутренних ГРУППАХ.

    На этой процедуре получены все числа отчёта. Калибровщик видит только
    внефолдовые баллы внутренних фолдов, поэтому обещанная вероятность
    не подгоняется под строку, которую модель уже видела.
    """
    from sklearn.isotonic import IsotonicRegression

    splits = group_splits(X_tr, y_tr, g_tr, inner, seed)
    raw = np.zeros(len(y_tr))
    for tr, te in splits:
        m = hgb(params)
        m.fit(X_tr.iloc[tr], y_tr[tr])
        raw[te] = m.predict_proba(X_tr.iloc[te])[:, 1]

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(raw, y_tr)

    final = hgb(params)
    final.fit(X_tr, y_tr)
    return final, iso


def build_artifact(X, y, groups, params=None, inner: int = 5,
                   seed: int = 42, verbose: bool = False):
    """Артефакт прода: одна модель на всех данных + изотонный калибровщик.

    cv передаётся списком групповых сплитов, а не числом: при числе
    CalibratedClassifierCV строит StratifiedKFold, который о копиях
    не знает. Именно это и было дефектом прежнего hgb_final.joblib.
    """
    from sklearn.calibration import CalibratedClassifierCV

    splits = group_splits(X, y, groups, inner, seed)
    clf = CalibratedClassifierCV(
        estimator=hgb(params),
        method="isotonic",
        cv=splits,
        ensemble=False,
    )
    clf.fit(X, y)

    if verbose:
        n_cal = len(getattr(clf, "calibrated_classifiers_", []))
        print(f"  калиброванных моделей: {n_cal} (ожидается 1 при "
              f"ensemble=False)")
        if n_cal != 1:
            print("  ВНИМАНИЕ: процедура не та, что задумана")
    return clf


def score_matrix_vector(models, X) -> np.ndarray:
    """Среднее по повторам: вектор, который идёт в scores.parquet."""
    return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)
