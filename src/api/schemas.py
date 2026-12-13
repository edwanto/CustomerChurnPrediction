"""Схемы запросов и ответов API.

Перечень признаков загружается из витрины при старте, а не перечисляется
в коде: 37 колонок — часть контракта данных, и дублирование списка в
исходниках гарантирует расхождение при изменении витрины.

Диапазоны значений намеренно не задаются. Блок 3 показал, что единицы
измерения счётных признаков различаются между половинами партии (§8.7),
поэтому фиксация границ в схеме закрепила бы непроверенное предположение.
Проверяются наличие, тип и конечность значения.
"""
from __future__ import annotations

from datetime import date
from typing import Annotated, Any, Union

from src.feature_store.events import (
    AppSession, ComplaintFiled, CouponUsed, CustomerRegistered,
    OrderPlaced, ProfileUpdated,
)

from pydantic import BaseModel, ConfigDict, Field, create_model


def build_feature_model(features: list[str]) -> type[BaseModel]:
    """Pydantic-модель на фактический набор признаков витрины."""
    fields: dict[str, Any] = {
        name: (float, Field(..., description=f"признак {name}"))
        for name in features
    }
    return create_model(
        "CustomerFeatures",
        __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
        **fields,
    )


class PredictionResponse(BaseModel):
    churn_probability: float = Field(..., ge=0.0, le=1.0,
                                     description="вероятность оттока")
    decision: bool = Field(..., description="решение при рабочем пороге")
    threshold: float = Field(..., description="использованный порог")
    model: str = Field(..., description="идентификатор модели")
    score_basis: str = Field(
        ..., description="природа балла: model — пересчёт артефактом "
                         "по присланным признакам, oof — внефолдовый "
                         "записанный балл")


class FeatureContribution(BaseModel):
    """Вклад одного признака в балл клиента."""

    feature: str = Field(..., description="имя признака")
    value: float = Field(..., description="значение у клиента")
    reference: float = Field(
        ..., description="опорное значение: медиана у клиентов низкой зоны")
    delta: float = Field(
        ..., description="изменение балла при замене на опорное: "
                         "положительное — признак повышает риск")
    direction: str = Field(..., description="повышает риск | понижает риск")


class ExplanationResponse(BaseModel):
    """Ответ /predict/explain: балл и признаки, которые его определяют."""

    churn_probability: float = Field(..., ge=0.0, le=1.0,
                                     description="балл клиента")
    decision: bool = Field(..., description="решение при пороге 1/3")
    threshold: float = Field(..., description="использованный порог")
    model: str = Field(..., description="идентификатор модели")
    score_basis: str = Field(
        ..., description="откуда балл: model — артефакт, oof — внефолдовый")
    reference_label: str = Field(
        ..., description="что взято за опорное значение")
    contributions: list[FeatureContribution] = Field(
        ..., description="признаки по убыванию модуля вклада")
    note: str = Field(..., description="оговорка о неаддитивности вкладов")


class BatchRequest(BaseModel):
    customers: list[dict[str, float]] = Field(
        ..., min_length=1, max_length=1000,
        description="список объектов с 37 признаками")


class BatchResponse(BaseModel):
    predictions: list[PredictionResponse]
    n: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    n_features: int
    database: str = "unknown"      # "ok" | "unavailable" | "unknown"


class ReadyResponse(BaseModel):
    status: str
    model: str
    database: str
    detail: str | None = None


class ModelInfoResponse(BaseModel):
    algorithm: str = Field(
        ..., description="фактический класс загруженного объекта")
    params: dict[str, Any]
    n_features: int
    features: list[str]
    threshold: float = Field(
        ..., description="порог онлайн-пути; записанное решение "
                         "пользуется порогами из docs/thresholds.csv")
    trained_on: int
    positives: int
    version: str = "unknown"


class FeatureResponse(BaseModel):
    customer_id: int
    as_of: str = Field(..., description="дата, на которую посчитаны признаки")
    stored_as_of: str = Field(..., description="дата, на которую они сохранены")
    recomputed: bool = Field(..., description="пересчитаны, а не прочитаны как есть")
    version: int
    # dict[str, Any], а не float: в признаках есть булевы индикаторы, и
    # приводить True к 1.0 значило бы менять то, что лежит в хранилище
    features: dict[str, Any]


class StoredPredictionRequest(BaseModel):
    customer_id: int = Field(..., ge=1)
    as_of: date | None = Field(
        None, description="дата расчёта; по умолчанию сохранённая")


class StoredPredictionResponse(PredictionResponse):
    """Записанное решение по внефолдовому баллу.

    Балл берётся из mart.customer_churn_scores: строка при обучении
    своего фолда не участвовала, поэтому число честное. Правило решения
    то же, что у онлайн-пути, — score >= 1/3: один порог на все маршруты.
    Поле risk_band остаётся, но это приоритет внутри контакта, а не
    решение о нём.

    Отличие от /predict только в природе балла: там пересчёт артефактом
    по присланным признакам (score_basis = model), здесь записанный
    внефолдовый балл (score_basis = oof).
    """

    decision: bool = Field(
        ..., description="контакт: churn_probability >= 1/3")
    threshold: float = Field(
        ..., description="порог решения 1/3, тот же что у /predict")
    score_basis: str = Field(
        ..., description="oof — внефолдовый записанный балл")
    risk_band: str = Field(
        ..., description="зона риска: high | medium | low")
    customer_id: int
    as_of: str = Field(
        ..., description="дата расчёта записанного решения (scored_at)")


class EventResponse(BaseModel):
    applied: bool
    created: bool = Field(..., description="состояние клиента создано этим событием")
    customer_id: int
    as_of: str
    version: int
    features: dict[str, Any]


# Размеченное объединение: тип события выбирает класс схемы, поэтому
# неверное тело даёт 422 с указанием поля, а не общий отказ.
EventPayload = Annotated[
    Union[CustomerRegistered, ProfileUpdated, AppSession, OrderPlaced,
          CouponUsed, ComplaintFiled],
    Field(discriminator="type"),
]
