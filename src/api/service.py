"""Загрузка данных, модель и предсказание.

Модель берётся из сохранённого артефакта models/hgb_final_grouped.joblib —
калиброванного, обученного ноутбуком 04 на всех 5074 строках (2006 профилей CORE).
Обучение при старте оставлено только аварийным путём: оно даёт in-sample
баллы, то есть модель отвечает по строкам, которые видела при обучении,
и её ответы не переносятся на новых клиентов.

Записанное решение — внефолдовый калиброванный балл и зона — лежит
в mart.customer_churn_scores; его отдаёт /predict/from-store.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src.utils.db import query_df

ROOT = Path(__file__).resolve().parents[2]
PARAMS_PATH = ROOT / "docs" / "model_params_hgb.json"
MODEL_PATH = ROOT / "models" / "hgb_final_grouped.joblib"
META_PATH = ROOT / "models" / "hgb_final_grouped.json"

try:
    ARTIFACT_VERSION = json.loads(META_PATH.read_text(encoding="utf-8"))["версия"]
except (OSError, KeyError, ValueError):
    ARTIFACT_VERSION = "hgb-37-isotonic-v2-grouped"
FIT_VERSION = "hgb-37-fit"

KEY = "customer_id"
LABEL = "churn"
TECH = {"load_id"}

# Рабочий порог онлайн-пути. Правило решения при отношении цены пропуска
# к цене ложного срабатывания 2:1: p >= c_FA / (c_FA + c_miss) = 1/3.
# На внефолдовых баллах канона (2006 профилей, scores.parquet) порог 1/3
# отбирает 403 строки (20.1 %), precision 0.7320, recall 0.8038, lift 4.00,
# 1.37 контакта на пойманного уходящего — практически политика 20 % охвата
# из docs/thresholds.csv (401 строка, precision 0.7332, 1.36 контакта).
THRESHOLD = 1.0 / 3.0


class FeatureMismatch(ValueError):
    """Набор признаков в запросе не совпадает с витриной."""

    def __init__(self, missing: list[str], extra: list[str]):
        self.missing = missing
        self.extra = extra
        parts = []
        if missing:
            parts.append(f"отсутствуют {len(missing)}: {missing[:5]}")
        if extra:
            parts.append(f"лишние {len(extra)}: {extra[:5]}")
        super().__init__("; ".join(parts))


@lru_cache(maxsize=1)
def _load_data() -> tuple[pd.DataFrame, np.ndarray]:
    """Витрина и выровненные по ключу метки."""
    X = query_df("select * from features.customer_features order by 1")
    y = query_df("select * from mart.churn_labels order by 1")

    xk = X[KEY].astype(str)
    yk = y[KEY].astype(str)
    if not xk.is_unique or not yk.is_unique:
        raise RuntimeError("ключ не уникален: соединение неоднозначно")
    if set(xk) != set(yk):
        raise RuntimeError("наборы ключей витрины и меток расходятся")

    labels = pd.Series(y[LABEL].to_numpy(), index=yk).loc[xk].to_numpy()
    return X.reset_index(drop=True), labels


@lru_cache(maxsize=1)
def get_features() -> tuple[str, ...]:
    X, _ = _load_data()
    return tuple(c for c in X.columns if c not in TECH and c != KEY)


@lru_cache(maxsize=1)
def get_params() -> dict:
    if not PARAMS_PATH.exists():
        return {}
    return json.loads(PARAMS_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load_model() -> tuple[object, str]:
    """Артефакт, если он есть; иначе обучение на всей витрине.

    Второй путь помечен "fit" не случайно: обучение на всей витрине
    означает, что каждый клиент попал в обучение, и ответ по нему заучен,
    а не предсказан.
    """
    if MODEL_PATH.exists():
        obj = joblib.load(MODEL_PATH)
        model = obj.get("model", obj) if isinstance(obj, dict) else obj
        n_in = getattr(model, "n_features_in_", None)
        if n_in is not None and int(n_in) != len(get_features()):
            raise RuntimeError(
                f"артефакт ждёт {n_in} признаков, витрина даёт "
                f"{len(get_features())}: порядок и состав не совпадают")
        return model, "artifact"

    X, y = _load_data()
    model = HistGradientBoostingClassifier(
        early_stopping=False, random_state=42, **get_params())
    model.fit(X[list(get_features())], y)
    return model, "fit"


def get_model():
    return _load_model()[0]


def model_source() -> str:
    return _load_model()[1]


def model_version() -> str:
    return ARTIFACT_VERSION if model_source() == "artifact" else FIT_VERSION


def _check_keys(payload: dict[str, float]) -> None:
    features = set(get_features())
    keys = set(payload)
    missing = sorted(features - keys)
    extra = sorted(keys - features)
    if missing or extra:
        raise FeatureMismatch(missing, extra)


def _to_frame(payload: dict[str, float]) -> pd.DataFrame:
    _check_keys(payload)
    features = list(get_features())
    values = np.array([payload[c] for c in features], dtype=float)
    if not np.isfinite(values).all():
        bad = [c for c, v in zip(features, values) if not np.isfinite(v)]
        raise ValueError(f"неконечные значения: {bad[:5]}")
    return pd.DataFrame([values], columns=features)



def get_oof_scores() -> "pd.DataFrame":
    """Внефолдовые баллы витрины: по одному на профиль, ключ customer_id.

    Это единственный балл, на котором считаются precision и recall
    политики контакта: строка при обучении своего фолда не участвовала.
    """
    scores = query_df("select * from mart.customer_churn_scores")
    if not scores["customer_id"].is_unique:
        raise RuntimeError("витрина баллов: ключ customer_id не уникален")
    return scores


def predict_stored(customer_id: int) -> dict | None:
    """Записанное внефолдовое решение по клиенту.

    Решение считается здесь же, по THRESHOLD, а не читается из зоны:
    одно правило решения на все маршруты.
    """
    scores = get_oof_scores()
    row = scores.loc[scores["customer_id"] == int(customer_id)]
    if row.empty:
        return None
    rec = row.iloc[0]
    proba = float(rec["churn_proba"])
    return {
        "churn_probability": proba,
        "decision": bool(proba >= THRESHOLD),
        "threshold": THRESHOLD,
        "score_basis": "oof",
        "risk_band": str(rec["risk_band"]),
        "model": str(rec["model_version"]),
        "as_of": pd.Timestamp(rec["scored_at"]).date().isoformat(),
    }


def predict_one(payload: dict[str, float]) -> dict:
    frame = _to_frame(payload)
    proba = float(get_model().predict_proba(frame)[:, 1][0])
    return {
        "churn_probability": proba,
        "decision": proba >= THRESHOLD,
        "threshold": THRESHOLD,
        "model": model_version(),
        "score_basis": "model",
    }


EXPLAIN_TOP_K = 5


@lru_cache(maxsize=1)
def _reference_profile() -> "pd.Series":
    """Опорный профиль: медиана признаков у клиентов низкой зоны.

    Вопрос, на который отвечает сравнение, деловой: чем этот клиент
    отличается от тех, кого мы не трогаем.
    """
    scores = get_oof_scores()
    low_ids = set(scores.loc[scores["risk_band"].astype(str) == "low",
                             "customer_id"].astype(int))
    X, _ = _load_data()
    mask = X["customer_id"].astype(int).isin(low_ids)
    if not mask.any():
        mask = pd.Series(True, index=X.index)
    feats = list(get_features())
    return X.loc[mask, feats].median(numeric_only=True)


def explain_one(payload: dict[str, float], top_k: int = EXPLAIN_TOP_K) -> dict:
    """Балл клиента и признаки, которые его определяют.

    Для каждого признака он заменяется опорным значением, модель считается
    заново, разница баллов и есть вклад. Все 38 вариантов считаются одним
    вызовом predict_proba, поэтому ответ укладывается в десятки миллисекунд.

    Вклады не аддитивны: изотонная калибровка нелинейна, и сумма
    изменений не равна разности баллов. Знак и порядок величины верны,
    точная сумма — нет.
    """
    frame = _to_frame(payload)
    feats = list(get_features())
    ref = _reference_profile()
    n = len(feats)

    batch = pd.concat([frame] + [frame] * n, ignore_index=True)
    for j, col in enumerate(feats):
        batch.loc[j + 1, col] = float(ref[col])
    probas = get_model().predict_proba(batch)[:, 1]
    base = float(probas[0])

    rows = []
    for j, col in enumerate(feats):
        delta = base - float(probas[j + 1])
        rows.append({
            "feature": col,
            "value": float(payload[col]),
            "reference": float(ref[col]),
            "delta": delta,
            "direction": "повышает риск" if delta > 0 else "понижает риск",
        })
    rows.sort(key=lambda r: abs(r["delta"]), reverse=True)

    return {
        "churn_probability": base,
        "decision": bool(base >= THRESHOLD),
        "threshold": THRESHOLD,
        "model": model_version(),
        "score_basis": "model",
        "reference_label": "медиана признаков у клиентов низкой зоны",
        "contributions": rows[:top_k],
        "note": ("замена одного признака опорным значением; вклады не "
                 "аддитивны из-за изотонной калибровки — знак и порядок "
                 "величины информативны, сумма не равна разности баллов"),
    }


def predict_batch(payloads: list[dict[str, float]]) -> list[dict]:
    frames = [_to_frame(p) for p in payloads]
    frame = pd.concat(frames, ignore_index=True)
    probas = get_model().predict_proba(frame)[:, 1]
    return [
        {
            "churn_probability": float(p),
            "decision": bool(p >= THRESHOLD),
            "threshold": THRESHOLD,
            "model": model_version(),
            "score_basis": "model",
        }
        for p in probas
    ]


def _model_meta() -> dict:
    """Метаданные артефакта: обучающая выборка канона, а не размер витрины."""
    return json.loads(META_PATH.read_text(encoding="utf-8"))


def model_info() -> dict:
    """Параметры модели. Набор ключей не расширяется: его читает схема ответа."""
    meta = _model_meta()
    return {
        "algorithm": type(get_model()).__name__,
        "params": get_params(),
        "n_features": len(get_features()),
        "features": list(get_features()),
        "threshold": THRESHOLD,
        "trained_on": meta["обучающих_строк"],
        "positives": meta["уходов"],
    }
