"""FastAPI-приложение проекта «Прогнозирование оттока».

Один процесс: API на /docs и одна страница на /ui.
Второго сервера нет. Postgres на демонстрации не подключается.

    uvicorn app.main:app --host 127.0.0.1 --port 8000 --log-level warning

Читает (всё с диска, ничего из сети):
    models/hgb_final.joblib                 обученная модель
    models/feats.json                       порядок 37 признаков CORE
    data/processed/features_dedup.parquet   2006 профилей CORE
    data/processed/scores.parquet           оценка на каждый профиль
    data/processed/quality.json             числа оценки качества

contribs.parquet удалён 10.12.2026: /customers/{id} отдаёт "вклады": null
и примечание, а не пустой список без объяснения.

Если артефактов нет, приложение всё равно стартует: /health вернёт 503
с перечнем отсутствующего, а не упадёт в трейсбеке на глазах комиссии.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

# Константы флагов стажа — единственный источник истины в state.py.
# Импорт защищён: пакет feature_store тянет psycopg, а на демонстрации
# базы может не быть. Запасные значения совпадают с state.py.
try:
    from src.feature_store.state import (
        TENURE_LOYAL_THRESHOLD,
        TENURE_NEW_THRESHOLD,
    )
except Exception:  # pragma: no cover - зависит от окружения
    TENURE_NEW_THRESHOLD, TENURE_LOYAL_THRESHOLD = 2, 12

ROOT = Path(__file__).resolve().parents[1]
PROC = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS = ROOT / "models"

MODEL_PATH = MODELS / "hgb_final.joblib"
FEATS_PATH = MODELS / "feats.json"
FEATURES_PATH = PROC / "features_dedup.parquet"
SCORES_PATH = PROC / "scores.parquet"
QUALITY_PATH = PROC / "quality.json"
CONTRIBS_PATH = PROC / "contribs.parquet"

app = FastAPI(
    title="Churn API",
    description=(
        "Прогноз оттока. Честная оценка — 2006 профилей CORE, "
        "AP 0.8582, интервал [0.8441; 0.8724]. Записанное решение "
        "отдаёт /predict/from-store: балл и зона читаются из "
        "scores.parquet, где действуют пороги 0.6926 и 0.1481 "
        "из docs/thresholds.csv."
    ),
    version="1.0",
)

# Пороги. Переопределяются из quality.json, но запасные значения должны
# совпадать с ним, иначе при отсутствии файла приложение покажет чужую картину.
# Значения — из docs/thresholds.csv (ноутбук 04): охват 10 % и 30 %.
DEFAULT_BANDS = {"high": 0.6926, "medium": 0.1481}


# --------------------------------------------------------------------------
# Загрузка артефактов
# --------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_assets() -> dict:
    """Прочитать всё один раз. Кэш снимает повторное чтение на каждый запрос."""
    missing = [p.name for p in (MODEL_PATH, FEATURES_PATH, SCORES_PATH)
               if not p.exists()]

    assets: dict = {"missing": missing}

    if FEATURES_PATH.exists():
        assets["features"] = pd.read_parquet(FEATURES_PATH)
    if SCORES_PATH.exists():
        # Сортировка при загрузке: файл пишется ноутбуком в порядке
        # features_dedup, а очередь должна идти по убыванию риска.
        # Порядок в parquet — деталь хранения, порядок очереди — контракт.
        assets["scores"] = (
            pd.read_parquet(SCORES_PATH)
            .sort_values("churn_proba", ascending=False, kind="mergesort")
            .reset_index(drop=True)
        )
    if MODEL_PATH.exists():
        assets["model"] = joblib.load(MODEL_PATH)
    if FEATS_PATH.exists():
        assets["feats"] = json.loads(FEATS_PATH.read_text(encoding="utf-8"))
    if QUALITY_PATH.exists():
        assets["quality"] = json.loads(QUALITY_PATH.read_text(encoding="utf-8"))
    if CONTRIBS_PATH.exists():
        assets["contribs"] = pd.read_parquet(CONTRIBS_PATH)

    bands = dict(DEFAULT_BANDS)
    bands_source = "docs/thresholds.csv"
    if "quality" in assets:
        q = assets["quality"]
        # В quality.json пороги лежат под двумя именами: "пороги" и
        # "bands". Читаем любой, чтобы правка одного ключа не оставила
        # сервис со старыми значениями.
        for key in ("bands", "пороги"):
            if q.get(key):
                bands.update(q[key])
                bands_source = "quality.json"
                break
    assets["bands"] = bands
    assets["bands_source"] = bands_source

    return assets


def band_of(proba: float, bands: dict) -> str:
    if proba >= bands["high"]:
        return "high"
    if proba >= bands["medium"]:
        return "medium"
    return "low"


@app.get("/health", tags=["служебное"])
def health():
    """Состояние: что загружено, чего не хватает."""
    a = load_assets()
    if a["missing"]:
        raise HTTPException(
            status_code=503,
            detail={
                "готово": False,
                "нет файлов": a["missing"],
                "что делать": (
                    "пересобрать артефакты витрины: "
                    "data/processed/quality.json и data/processed/scores.parquet"
                ),
            },
        )
    return {
        "готово": True,
        "профилей": int(len(a["features"])),
        "оценок": int(len(a["scores"])),
        "модель": "hgb_final",
        "пороги": a["bands"],
        "источник порогов": a["bands_source"],
    }


@app.get("/quality", tags=["качество"])
def quality():
    p = PROC / "quality.json"
    if not p.exists():
        raise HTTPException(
            503,
            "data/processed/quality.json отсутствует — "
            "пересоберите артефакты витрины",
        )
    return json.loads(p.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# Очередь
# --------------------------------------------------------------------------

@app.get("/customers", tags=["очередь"])
def customers(
    band: Literal["low", "medium", "high"] | None = None,
    limit: int = Query(8, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    """Клиенты по убыванию риска. По умолчанию восемь — столько читается на видео.

    scores.parquet уже отсортирован при загрузке (см. load_assets),
    поэтому head/tail ниже режут именно очередь по риску, а не порядок
    строк в файле.
    """
    a = load_assets()
    if "scores" not in a:
        raise HTTPException(503, "data/processed/scores.parquet отсутствует")

    df = a["scores"]
    if band:
        df = df[df["risk_band"] == band]

    cols = [c for c in (
        "customer_id", "churn_proba", "risk_band",
        "tenure", "complain", "day_since_last_order", "order_count",
    ) if c in df.columns]

    page = df.head(offset + limit).tail(limit)
    return {
        "всего": int(len(df)),
        "порог": band,
        "показано": int(len(page)),
        "клиенты": page[cols].round({"churn_proba": 4}).to_dict("records"),
    }


@app.get("/customers/{customer_id}", tags=["очередь"])
def customer(customer_id: int):
    """Один клиент: оценка и вклады признаков в логарифме шансов."""
    a = load_assets()
    if "scores" not in a:
        raise HTTPException(503, "scores.parquet отсутствует")

    row = a["scores"][a["scores"]["customer_id"] == customer_id]
    if row.empty:
        raise HTTPException(404, f"клиент {customer_id} не найден")

    rec = row.iloc[0]
    out = {
        "customer_id": int(rec["customer_id"]),
        "churn_proba": round(float(rec["churn_proba"]), 4),
        "risk_band": str(rec["risk_band"]),
    }

    # Вклады: если посчитаны заранее — отдаём, иначе честно говорим, что нет.
    out["вклады"] = None
    c = a.get("contribs")
    if c is None:
        out["примечание"] = "contribs.parquet отсутствует"
    else:
        side = c[c["customer_id"] == customer_id]
        if side.empty:
            out["примечание"] = f"вклады для {customer_id} не считались"
        else:
            side = side.reindex(
                side["вклад"].abs().sort_values(ascending=False).index
            ).head(8)
            out["вклады"] = (
                side[["признак", "вклад"]]
                .round({"вклад": 4}).to_dict("records")
            )

    return out


# --------------------------------------------------------------------------
# Записанное решение
# --------------------------------------------------------------------------

class FromStoreRequest(BaseModel):
    """Клиент присылает только идентификатор."""

    customer_id: int = Field(..., description="идентификатор клиента")

    model_config = {
        "json_schema_extra": {"examples": [{"customer_id": 50963}]}
    }


@app.post("/predict/from-store", tags=["очередь"],
          summary="Записанное решение по customer_id")
def predict_from_store(body: FromStoreRequest):
    """Балл и зона читаются из scores.parquet, а не считаются заново.

    Здесь отдаётся ровно то решение, которое записал ноутбук 04, поэтому
    ответ совпадает с записанной оценкой по построению. Пересчёт на
    произвольных признаках — /score.
    """
    a = load_assets()
    if "scores" not in a:
        raise HTTPException(503, "data/processed/scores.parquet отсутствует")

    row = a["scores"][a["scores"]["customer_id"] == body.customer_id]
    if row.empty:
        raise HTTPException(
            404,
            f"нет записанного решения для {body.customer_id}: "
            f"пересчитайте scores.parquet",
        )

    rec = row.iloc[0]
    return {
        "customer_id": int(rec["customer_id"]),
        "churn_probability": round(float(rec["churn_proba"]), 6),
        "risk_band": str(rec["risk_band"]),
        "model": "hgb_final",
        "source": "data/processed/scores.parquet",
    }


# --------------------------------------------------------------------------
# Песочница
# --------------------------------------------------------------------------

class Score(BaseModel):
    """Пересчёт для конкретного клиента: база — его профиль из витрины.

    Все поля, кроме day_since_last_order_is_null, обязательны. Умолчаний
    нет намеренно: раньше пустой запрос подставлял «новый клиент,
    жаловался, молчит 11 дней» и возвращал 1.0 — ответ, описывающий
    не то, что спросили.
    """

    customer_id: int = Field(
        ..., ge=1, description="клиент-основа, чей профиль берём за базу")
    tenure: int = Field(..., ge=0, le=61, description="стаж в месяцах")
    complain: int = Field(..., ge=0, le=1, description="жалоба: 0 нет, 1 да")
    day_since_last_order: int = Field(
        ..., ge=0, le=60, description="дней с заказа")
    day_since_last_order_is_null: bool = Field(
        False, description="заказа не было, день неизвестен")

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {"customer_id": 50021, "tenure": 1, "complain": 1,
                 "day_since_last_order": 11},
                {"customer_id": 50021, "tenure": 20, "complain": 0,
                 "day_since_last_order": 2},
            ]
        },
    )


@app.post("/score", tags=["песочница"])
def score(body: Score):
    """Пересчитать оценку клиента при изменённых признаках.

    База — профиль указанного клиента из features_dedup. Три поля
    заменяются, производные флаги пересчитываются по тем же константам,
    что в src/feature_store/state.py, иначе модель увидит несогласованный
    набор.

    Раньше базой был X.iloc[[idxmax(churn_proba)]] — клиент с максимальным
    in-sample баллом (тех самых 260 > 0.9). Ответ нельзя было отнести
    ни к кому, а пустой запрос давал 1.0.
    """
    a = load_assets()
    if "model" not in a or "features" not in a:
        raise HTTPException(503, "модель или профили не загружены")

    feats = a["feats"]
    X = a["features"]

    hit = np.flatnonzero(X["customer_id"].to_numpy() == body.customer_id)
    if hit.size == 0:
        raise HTTPException(404, f"клиент {body.customer_id} не найден")

    row = X.iloc[[int(hit[0])]].copy()

    row["tenure"] = body.tenure
    row["complain"] = body.complain
    row["day_since_last_order"] = body.day_since_last_order
    row["day_since_last_order_is_null"] = body.day_since_last_order_is_null

    # Флаги стажа в БД — generated. При ручной правке их надо пересчитать.
    if "flag_tenure_new" in row.columns:
        row["flag_tenure_new"] = body.tenure < TENURE_NEW_THRESHOLD
    if "flag_tenure_loyal" in row.columns:
        row["flag_tenure_loyal"] = body.tenure >= TENURE_LOYAL_THRESHOLD

    proba = float(a["model"].predict_proba(row[feats])[0, 1])
    return {
        "customer_id": body.customer_id,
        "churn_proba": round(proba, 4),
        "risk_band": band_of(proba, a["bands"]),
        "вход": body.model_dump(),
    }


# --------------------------------------------------------------------------
# Интерфейс
# --------------------------------------------------------------------------

@app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
def ui():
    """Одна страница: очередь, качество, песочница. Без фреймворков."""
    return (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/", include_in_schema=False)
def root():
    return HTMLResponse(
        '<meta charset="utf-8"><p style="font:20px sans-serif;padding:24px">'
        'Интерфейс — <a href="/ui">/ui</a><br>API — <a href="/docs">/docs</a></p>'
    )
