"""API для интеграции: восемь маршрутов. Запуск: uvicorn src.api.main:app --port 8001"""
from __future__ import annotations

from contextlib import asynccontextmanager

import math

import pandas as pd

from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from datetime import date

from fastapi import Depends, FastAPI, HTTPException, Response

from src.api.deps import GROUP, TOPIC, check_database, get_bus, get_store
from src.api.schemas import (
    BatchRequest, BatchResponse, EventPayload, EventResponse, FeatureResponse,
    HealthResponse, ModelInfoResponse, PredictionResponse, ReadyResponse,
    StoredPredictionRequest, StoredPredictionResponse, build_feature_model,
    ExplanationResponse,
)
from src.api.service import (
    FeatureMismatch, get_features, get_model, model_info, model_version,
    predict_batch, predict_one,
)
from src.feature_store.batch import (
    AsOfTooEarly, UnknownCustomer, resolve_features,
)

from src.utils.db import query_df

from sqlalchemy.exc import OperationalError

Features = build_feature_model(list(get_features()))

# Граница средней зоны из docs/thresholds.csv (ноутбук 04). Условие
# proba >= 0.1202 и условие risk_band != "low" — одно и то же: контакт
# начинается там, где начинается средняя зона. Высокая + средняя дают
# 30 % строк и совместную полноту 0.9210 (docs/decision_card.csv).
from src.api.service import (THRESHOLD as _RULE_THRESHOLD,
                              predict_stored, explain_one)

CONTACT_THRESHOLD = _RULE_THRESHOLD  # единое правило: score >= 1/3


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_model()          # прогрев: загрузка артефакта при старте, а не на первом запросе
    yield


app = FastAPI(
    title="Customer Churn Prediction API",
    version="1.0.0",
    description=(
        "Предсказание вероятности оттока по 37 признакам витрины "
        "features.customer_features. Онлайн-путь /predict решает по порогу "
        "0.3333 — правило c_FA / (c_FA + c_miss) при отношении цен 2:1. "
        "Записанное решение отдаёт /predict/from-store: оно читает внефолдовый "
        "балл из mart.customer_churn_scores и решает по тому же правилу. Зоны "
        "0.7367 и 0.1202 из docs/thresholds.csv — приоритет внутри контакта, "
        "а не решение о нём."
    ),
    lifespan=lifespan,
)


def _json_safe(value):
    """Приводит значение к виду, который переживает json.dumps.

    FastAPI возвращает в теле ошибки исходное значение поля. Если это
    NaN или бесконечность, стандартный сериализатор падает, и клиент
    вместо 422 получает 500. Нечисловые float заменяются на строку.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request, exc):
    return JSONResponse(
        status_code=422,
        content={"detail": _json_safe(jsonable_encoder(exc.errors()))},
    )


@app.get("/health", response_model=HealthResponse, summary="Живость сервиса")
def health() -> HealthResponse:
    """Liveness: сервис отвечает. Код 200 всегда, даже без базы.

    Перезапуск контейнера из-за мигнувшей базы — неверная реакция;
    отводить трафик должен /health/ready.
    """
    try:
        get_model()
        loaded = True
    except Exception:
        loaded = False
    db_ok, _ = check_database()
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        n_features=len(get_features()),
        database="ok" if db_ok else "unavailable",
    )


@app.get("/health/ready", response_model=ReadyResponse,
         summary="Готовность принимать трафик")
def ready(response: Response) -> ReadyResponse:
    """Readiness: 503, если модель не загружена или база недоступна.

    Именно этот эндпоинт вешается на healthcheck в docker-compose:
    контейнер жив, но не готов — его надо вывести из балансировки.
    """
    try:
        get_model()
        model_ok = True
    except Exception:
        model_ok = False
    db_ok, db_detail = check_database()
    ok = model_ok and db_ok

    response.status_code = 200 if ok else 503
    return ReadyResponse(
        status="ok" if ok else "unavailable",
        model="ok" if model_ok else "error",
        database="ok" if db_ok else "unavailable",
        detail=None if ok else (db_detail if not db_ok else "модель не загружена"),
    )


@app.get("/model/info", response_model=ModelInfoResponse,
         summary="Параметры модели")
def info() -> ModelInfoResponse:
    """algorithm называет фактический класс загруженного объекта.

    CalibratedClassifierCV — артефакт из models/hgb_final_grouped.joblib;
    HistGradientBoostingClassifier — аварийный путь обучения на витрине.
    params при этом всегда параметры HGB из docs/model_params_hgb.json:
    обёртка калибровки своих гиперпараметров не имеет.

    version берётся из service.model_version(), а не из config.MODEL_VERSION:
    ответ обязан называть ту же строку, что /predict, иначе два маршрута
    одного сервиса называют модель по-разному.
    """
    data = dict(model_info())
    data.setdefault("version", model_version())
    return ModelInfoResponse(**data)


@app.post("/predict", response_model=PredictionResponse,
          summary="Вероятность оттока для одного клиента")
def predict(payload: Features) -> PredictionResponse:
    try:
        return PredictionResponse(**predict_one(payload.model_dump()))
    except FeatureMismatch as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/predict/explain", response_model=ExplanationResponse,
          summary="Почему у клиента такой балл")
def predict_explain(payload: Features) -> ExplanationResponse:
    """Признаки, которые определяют балл клиента.

    Для каждого из 37 признаков он заменяется опорным значением — медианой
    у клиентов низкой зоны — и балл считается заново. Разница показывает,
    что именно двигает прогноз: у этого клиента, а не в модели вообще.

    Глобальная важность (стаж 69.1 % суммарного вклада) считается иначе —
    аблацией по группам в ноутбуке 03; эти два ответа не заменяют друг друга.
    """
    try:
        return ExplanationResponse(**explain_one(payload.model_dump()))
    except FeatureMismatch as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/predict/batch", response_model=BatchResponse,
          summary="Вероятности для списка клиентов")
def predict_many(payload: BatchRequest) -> BatchResponse:
    try:
        rows = predict_batch(payload.customers)
    except FeatureMismatch as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return BatchResponse(
        predictions=[PredictionResponse(**r) for r in rows],
        n=len(rows),
    )


def _store_or_503(store):
    if store is None:
        raise HTTPException(
            status_code=503,
            detail="хранилище признаков недоступно: нет соединения с базой")
    return store


def _query_or_503(fn, *args, **kwargs):
    """Отказ базы во время запроса — тоже 503, а не 500.

    get_store() проверяет доступность только при создании и кэширует
    результат; если база упала позже, ошибка всплывает уже в запросе.
    """
    try:
        return fn(*args, **kwargs)
    except OperationalError as exc:
        raise HTTPException(
            status_code=503,
            detail="хранилище признаков недоступно: нет соединения с базой",
        ) from exc


@app.get("/features/{customer_id}", response_model=FeatureResponse,
         summary="Признаки клиента на дату")
def read_features(customer_id: int, as_of: date | None = None,
                  store=Depends(get_store)) -> FeatureResponse:
    """Читает признаки из онлайн-хранилища.

    Дата по умолчанию — та, на которую сделана загрузка. Более поздняя
    дата пересчитывает признаки: день с последнего заказа и стаж растут.
    Более ранняя отвергается, потому что история событий не хранится.
    """
    store = _store_or_503(store)
    try:
        resolved = _query_or_503(resolve_features, store, customer_id, as_of)
    except UnknownCustomer as exc:
        raise HTTPException(status_code=404,
                            detail=f"клиент {exc} не найден в хранилище") from exc
    except AsOfTooEarly as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return FeatureResponse(
        customer_id=resolved.customer_id,
        as_of=resolved.as_of.isoformat(),
        stored_as_of=resolved.stored_as_of.isoformat(),
        recomputed=resolved.recomputed,
        version=resolved.version,
        features=resolved.features,
    )


RECORDED_SQL = """
    select churn_proba, risk_band, model_version, scored_at
    from mart.customer_churn_scores
    where customer_id = {cid}
"""


def _read_recorded(customer_id: int):
    """Записанное решение из mart.customer_churn_scores.

    Подстановка через f-строку, а не параметром: query_df в src.utils.db
    параметров не принимает. customer_id приходит из pydantic как int
    с ограничением ge=1, поэтому подстановка безопасна.
    """
    df = query_df(RECORDED_SQL.format(cid=int(customer_id)))
    if df.empty:
        return None
    return df.iloc[0]


@app.post("/predict/from-store", response_model=StoredPredictionResponse,
          summary="Записанное решение по customer_id")
def predict_from_store(payload: StoredPredictionRequest,
                       ) -> StoredPredictionResponse:
    """Балл и зона читаются из таблицы, а не считаются заново.

    Балл берётся внефолдовый: строка при обучении своего фолда не
    участвовала, поэтому число честное. Артефакт обучен на всех 2006
    профилях, поэтому его ответ по ним завышен: на тех же 2006 профилях
    средний модуль разрыва 0.1076, максимум 0.7751, при одном пороге
    расходятся 166 решений (8.3 %). Разрыв — это in-sample против
    внефолдового балла, а не различие источников признаков.
    Пересчёт на произвольных признаках для нового клиента — /predict.
    """
    stored = _query_or_503(predict_stored, payload.customer_id)
    if stored is None:
        raise HTTPException(
            status_code=404,
            detail=(f"нет записанного решения для customer_id="
                    f"{payload.customer_id}: пересчитайте "
                    f"mart.customer_churn_scores в ноутбуке 04"),
        )

    if payload.as_of is not None and payload.as_of.isoformat() != stored["as_of"]:
        raise HTTPException(
            status_code=409,
            detail=(f"записанное решение относится к снимку "
                    f"{stored['as_of']}, запрошен "
                    f"{payload.as_of.isoformat()}; расчёт на произвольную "
                    f"дату доступен через /predict"),
        )

    # Балл, решение и порог считаются в одном месте — service.predict_stored.
    return StoredPredictionResponse(
        **stored, customer_id=int(payload.customer_id))


@app.post("/events", response_model=EventResponse, status_code=201,
          summary="Событие клиента")
def publish_event(payload: EventPayload, as_of: date | None = None,
                  store=Depends(get_store),
                  bus=Depends(get_bus)) -> EventResponse:
    """Принимает событие, проводит его через шину и обновляет хранилище.

    Потребитель вызывается синхронно, чтобы результат был виден в ответе.
    В настоящем развёртывании он работает отдельным процессом.
    """
    from src.feature_store.consumer import run_once

    store = _store_or_503(store)
    moment = as_of or payload.event_time.date()
    created = _query_or_503(store.get, payload.customer_id) is None

    bus.publish(TOPIC, payload.model_dump(mode="json"))
    outcome = run_once(bus, store, TOPIC, GROUP, limit=1000, as_of=moment)

    if outcome.rejected:
        raise HTTPException(status_code=400, detail=outcome.rejected[0])

    if outcome.applied == 0:
        raise HTTPException(
            status_code=422,
            detail=(f"событие {payload.event_time.isoformat()} не применено: "
                    f"оно позже даты расчёта {moment.isoformat()}; "
                    f"передайте as_of не раньше даты события"))

    try:
        resolved = _query_or_503(resolve_features, store,
                                 payload.customer_id, moment)
    except UnknownCustomer as exc:
        raise HTTPException(status_code=404,
                            detail=f"клиент {exc} не найден в хранилище") from exc
    except AsOfTooEarly as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return EventResponse(
        applied=True,
        created=created,
        customer_id=resolved.customer_id,
        as_of=resolved.as_of.isoformat(),
        version=resolved.version,
        features=resolved.features,
    )


if __name__ == '__main__':
    import uvicorn
    uvicorn.run('src.api.main:app', host='127.0.0.1', port=8001)
