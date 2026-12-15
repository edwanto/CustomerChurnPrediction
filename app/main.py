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
    data/processed/contribs.parquet         вклады признаков (если посчитаны)

Если артефактов нет, приложение всё равно стартует: /health вернёт 503
с перечнем отсутствующего, а не упадёт в трейсбеке на глазах комиссии.

ВКЛАДЫ ПРИЗНАКОВ
----------------
contribs.parquet считается tools/make_contribs.py: SHAP по каждому из пяти
оценщиков калибратора, агрегация по 18 группам (4 one-hot блока,
6 коррелированных кластеров, 8 одиночных признаков).

Колонка "вклад" — в логарифме шансов (decision_function базовой модели).
Сумма вкладов плюс база равна сырому баллу с точностью 1e-13, поэтому
числа складываются; но складывать их в проценты вероятности нельзя.

Отдаются ВСЕ группы, а не топ-8: словарь расшифровок на странице строится
из того, что пришло, и при обрезке он либо расходился с таблицей, либо
скрывал признаки, которые понадобятся при открытии другого клиента.
Сортировка по модулю вклада сохраняется: крупнейшие сверху.

Единица названа в ответе полем "единица_вклада", а не подразумевается:
+11.7 в логарифме шансов — это рост шансов в 120 тысяч раз, и прочитать
это как "плюс 1170 процентов" слишком легко.

Файл читается в load_assets() один раз и кэшируется (lru_cache). Если он
появился после запуска сервиса, нужен перезапуск — иначе /customers/{id}
честно ответит "contribs.parquet отсутствует".

ДВА ИСТОЧНИКА БАЛЛА — И ЭТО НЕ ДЕФЕКТ
-------------------------------------
/predict/from-store и /customers читают scores.parquet: там лежит
ВНЕФОЛДОВЫЙ балл (клиент не участвовал в обучении фолда, который его
оценил). Это честная оценка, на ней считаны все пороги.

/score пересчитывает балл артефактом models/hgb_final.joblib, который
обучен на всех 2006 профилях. Для клиента из витрины это in-sample балл.

ЧТО ТАКОЕ /score И ЧЕМ ОН НЕ ЯВЛЯЕТСЯ
-------------------------------------
Это НЕ оценка абстрактного клиента. Модели нужны 37 признаков, а форма
даёт 4. Остальные 33 берутся из записанной строки указанного клиента,
и только три поля заменяются. Поэтому customer_id обязателен.

Значит вопрос маршрута: «что будет, если у ЭТОГО клиента изменится
стаж, жалоба или давность заказа». Вопрос «какой риск у клиента со
стажем 6» требует значений всех 37 признаков, и здесь он не решается.

Практическая ценность — не ранжирование, а проверка чувствительности:
видно, что модель не аддитивна и что производные флаги стажа весят
больше, чем жалоба. Пример: стаж 0→2 обнуляет flag_tenure_new и роняет
балл на 0.19, хотя жалоба при этом появляется.

Когда поля изменены, сравниваются ДВА РАЗНЫХ ПРОФИЛЯ, и разница с
записанным баллом объясняется и правкой, и базой. Утверждение
«in-sample выше внефолдового» верно только для одного и того же профиля.
Поэтому ответ содержит "признаки_изменены", исходные значения
в "записано" и подпись, сформулированную по факту.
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

# Сколько групп карточка показывает. None — все 18.
# Словарь расшифровок на странице строится из имён, которые пришли в ответе,
# поэтому обрезка до топ-8 делала словарь либо короче таблицы, либо с
# признаками, которых в таблице нет. Показываем всё: групп всего 18.
TOP_CONTRIBS: int | None = None

app = FastAPI(
    title="Churn API",
    description=(
        "Прогноз оттока за 3 месяца. Честная оценка на 2006 профилях CORE: "
        "AP 0.8209, интервал [0.7715; 0.8624]. "
        "Записанное решение отдаёт /predict/from-store: балл и зона читаются "
        "из scores.parquet (внефолдовая база, score_basis = oof), где "
        "действуют пороги 0.7367 и 0.1202. "
        "/score пересчитывает балл артефактом для профиля указанного клиента "
        "с изменёнными полями (база model, in-sample). "
        "Рабочая зона 17 %: порог 0.4613, precision 0.7918, recall 0.7357."
    ),
    version="1.4",
)

# Пороги. Переопределяются из quality.json, но запасные значения должны
# совпадать с ним, иначе при отсутствии файла приложение покажет чужую картину.
# Значения — охват 10 % и 30 % на внефолдовом векторе (make_artifacts --write).
DEFAULT_BANDS = {"high": 0.7367, "medium": 0.1202}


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
        # Сортировка при загрузке: файл пишется make_artifacts в порядке
        # убывания балла, но порядок в parquet — деталь хранения,
        # а порядок очереди — контракт.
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
    # Пока файл не прочитан, источник — сами константы, а не thresholds.csv:
    # при отсутствии quality.json приложение работает на этих числах,
    # и /health не должен ссылаться на файл, который не читался.
    bands_source = "встроенные DEFAULT_BANDS"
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

    # Если файл и константы разошлись, это надо назвать, а не молча выбрать
    # одно из двух: расхождение означает, что артефакты пересобраны,
    # а константы в коде — нет.
    if bands_source == "quality.json":
        diff = {k: round(float(bands[k]) - DEFAULT_BANDS[k], 6)
                for k in DEFAULT_BANDS
                if abs(float(bands[k]) - DEFAULT_BANDS[k]) > 1e-4}
        if diff:
            assets["bands_note"] = (
                f"DEFAULT_BANDS в коде расходятся с quality.json на {diff}; "
                f"действуют значения из quality.json"
            )

    return assets


def honest_ap(quality: dict) -> float | None:
    """AP честной оценки из quality.json, под каким бы ключом он ни лежал.

    Ключ называется не одинаково в разных версиях файла, а /health раньше
    читал единственное имя и при несовпадении молча отдавал null рядом
    с 2006 профилями. Страница берёт AP из "оценки", поэтому и здесь
    порядок поиска тот же: сначала явный ключ, потом последняя ступень.
    """
    for key in ("ap_калиброванного", "ap"):
        v = quality.get(key)
        if isinstance(v, (int, float)):
            return float(v)
    lst = quality.get("оценки")
    if isinstance(lst, list) and lst:
        v = lst[-1].get("ap") if isinstance(lst[-1], dict) else None
        if isinstance(v, (int, float)):
            return float(v)
    return None


def band_of(proba: float, bands: dict) -> str:
    if proba >= bands["high"]:
        return "high"
    if proba >= bands["medium"]:
        return "medium"
    return "low"


def contribs_for(contribs: pd.DataFrame,
                 customer_id: int) -> tuple[list | None, str | None]:
    """Вклады одного клиента: по модулю вклада, без округления.

    Округление здесь убрано намеренно. Раньше сервер округлял до четырёх
    знаков, а страница — до трёх через toFixed(3). Двойное округление
    теряло последний разряд: 11.822533 -> 11.8225 -> "11.822", тогда как
    прямое округление до трёх даёт "11.823". Причина: 11.8225 не
    представимо в двоичной дроби точно и хранится как 11.82249999...

    Форматирование — дело того, кто показывает. Сервер отдаёт значение.
    """
    side = contribs[contribs["customer_id"] == customer_id]
    if side.empty:
        return None, f"вклады для {customer_id} не считались"

    side = side.reindex(
        side["вклад"].abs().sort_values(ascending=False).index
    )
    if TOP_CONTRIBS is not None:
        side = side.head(TOP_CONTRIBS)

    rows = [
        {"признак": str(r["признак"]), "вклад": float(r["вклад"])}
        for _, r in side[["признак", "вклад"]].iterrows()
    ]
    return rows, None


@app.get("/health", tags=["служебное"])
def health():
    """Состояние: что загружено, чего не хватает, какие пороги действуют."""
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

    q = a.get("quality", {})
    out = {
        "готово": True,
        "профилей": int(len(a["features"])),
        "оценок": int(len(a["scores"])),
        "модель": "hgb_final",
        "пороги": a["bands"],
        "источник порогов": a["bands_source"],
        "ap": honest_ap(q),
        "ди_ap": q.get("ди"),
        "база_балла": {
            "/predict/from-store, /customers": "oof (scores.parquet)",
            "/score": "model (артефакт, in-sample)",
        },
        "вклады": {
            "есть": "contribs" in a,
            "единица": "логарифм шансов",
            "групп": (
                int(a["contribs"]["признак"].nunique())
                if "contribs" in a else None
            ),
        },
    }
    if q.get("зона_17"):
        out["зона_17"] = q["зона_17"]
    if q.get("гранулярность"):
        out["гранулярность"] = q["гранулярность"]
    if a.get("bands_note"):
        out["замечание"] = a["bands_note"]
    return out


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
    """Клиенты по убыванию риска.

    limit по умолчанию 8 — столько помещается на экран без прокрутки.
    Страница /ui запрашивает 12 явно: в её вёрстке влезает больше.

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
        "score_basis": "oof",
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
        "score_basis": "oof",
        "вклады": None,
        "единица_вклада": None,
    }

    c = a.get("contribs")
    if c is None:
        out["примечание"] = (
            "contribs.parquet отсутствует: посчитайте tools/make_contribs.py "
            "и перезапустите сервис"
        )
    else:
        rows, note = contribs_for(c, customer_id)
        out["вклады"] = rows
        if note:
            out["примечание"] = note
        else:
            # Единица называется в ответе, а не подразумевается: без неё
            # +11.7 читается как "плюс 1170 процентов".
            out["единица_вклада"] = "логарифм шансов базовой модели"
            out["база_вкладов"] = (
                "артефакт, обученный на всех профилях (in-sample)"
            )
            out["показано_групп"] = len(rows)
            out["всего_групп"] = int(c["признак"].nunique())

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

    Здесь отдаётся внефолдовая оценка (score_basis = oof): балл клиента
    посчитан фолдом, в обучении которого он не участвовал, поэтому ответ
    совпадает с записанной оценкой по построению и не завышен.
    Пересчёт на артефакте — /score (score_basis = model).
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
        "score_basis": "oof",
        "source": "data/processed/scores.parquet",
    }


# --------------------------------------------------------------------------
# Песочница
# --------------------------------------------------------------------------

class Score(BaseModel):
    """Пересчёт профиля указанного клиента при изменённых полях.

    Клиент обязателен: модели нужны 37 признаков, форма даёт 4. Остальные
    33 берутся из его записанной строки. Это не оценка абстрактного
    клиента, а ответ на вопрос «что будет, если у этого клиента изменится
    стаж, жалоба или давность заказа».

    Все поля обязательны. Умолчаний нет намеренно: раньше пустой запрос
    подставлял «новый клиент, жаловался, молчит 11 дней» и возвращал 1.0 —
    ответ, описывающий не то, что спросили.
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


@app.post("/score", tags=["песочница"],
          summary="Пересчёт профиля клиента с изменёнными полями")
def score(body: Score):
    """Пересчитать балл для профиля клиента при изменённых признаках.

    База — профиль указанного клиента из features_dedup. Три поля
    заменяются, производные флаги пересчитываются по тем же константам,
    что в src/feature_store/state.py, иначе модель увидит несогласованный
    набор.

    Балл считается артефактом, обученным на всех 2006 профилях, поэтому
    для клиента из витрины он in-sample (score_basis = model). Но
    утверждение «in-sample выше внефолдового» верно только когда поля
    не менялись: при изменённых полях сравниваются два разных профиля,
    и разница объясняется и правкой, и базой. Поэтому ответ содержит
    "признаки_изменены", исходные значения в "записано" и подпись,
    сформулированную по факту.

    Смысл маршрута — увидеть, как отвечает модель на другую комбинацию
    полей у этого клиента. Это не честная оценка риска и не оценка
    абстрактного клиента.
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
    orig = row.iloc[0]

    # Исходные значения профиля: без них страница показала бы «было» только
    # для клиентов видимой очереди (их 12), а не для любого из 2006.
    was = {
        "tenure": int(orig["tenure"]),
        "complain": int(orig["complain"]),
        "day_since_last_order": int(orig["day_since_last_order"]),
        "day_since_last_order_is_null": bool(
            orig.get("day_since_last_order_is_null", False)
        ),
    }

    # Сравнение до правки: нужно, чтобы отличить «та же база» от «другой
    # профиль». Без него подпись утверждала бы рост там, где балл упал.
    changed = (
        was["tenure"] != body.tenure
        or was["complain"] != body.complain
        or was["day_since_last_order"] != body.day_since_last_order
        or was["day_since_last_order_is_null"]
           != body.day_since_last_order_is_null
    )

    # Какие поля и как изменились — списком, чтобы страница не повторяла
    # это сравнение у себя и не разошлась с сервером.
    shifts = []
    if was["tenure"] != body.tenure:
        shifts.append({"поле": "стаж",
                       "было": was["tenure"], "стало": body.tenure})
    if was["complain"] != body.complain:
        shifts.append({"поле": "жалоба",
                       "было": was["complain"], "стало": body.complain})
    if was["day_since_last_order"] != body.day_since_last_order:
        shifts.append({"поле": "дней с заказа",
                       "было": was["day_since_last_order"],
                       "стало": body.day_since_last_order})

    row["tenure"] = body.tenure
    row["complain"] = body.complain
    row["day_since_last_order"] = body.day_since_last_order
    row["day_since_last_order_is_null"] = body.day_since_last_order_is_null

    # Флаги стажа в БД — generated. При ручной правке их надо пересчитать.
    new_flag = None
    if "flag_tenure_new" in row.columns:
        row["flag_tenure_new"] = body.tenure < TENURE_NEW_THRESHOLD
        if "flag_tenure_new" in orig.index:
            new_flag = {
                "было": bool(orig["flag_tenure_new"]),
                "стало": bool(body.tenure < TENURE_NEW_THRESHOLD),
            }
    if "flag_tenure_loyal" in row.columns:
        row["flag_tenure_loyal"] = body.tenure >= TENURE_LOYAL_THRESHOLD

    proba = float(a["model"].predict_proba(row[feats])[0, 1])

    if changed:
        note = (
            "считается профиль, который вы задали: изменённые поля и есть "
            "вход модели, остальные 33 признака взяты у клиента. Записанный "
            "балл относится к другому профилю, поэтому их разница не "
            "говорит о качестве модели"
        )
    else:
        note = (
            "признаки совпадают с витриной: балл артефакта in-sample и выше "
            "внефолдового из /predict/from-store по построению"
        )

    # Смена флага стажа объясняет «неожиданное» направление: стаж 0 -> 2
    # обнуляет flag_tenure_new, а он в SHAP весит больше, чем жалоба.
    # Без этой строки человек видит «жалоба появилась, риск упал» и
    # считает это ошибкой.
    if new_flag and new_flag["было"] != new_flag["стало"]:
        note += (
            f". флаг flag_tenure_new сменился {new_flag['было']} → "
            f"{new_flag['стало']}: он весомее правки жалобы, поэтому "
            f"направление балла может не совпасть с ожиданием"
        )

    return {
        "customer_id": body.customer_id,
        "churn_proba": round(proba, 4),
        "risk_band": band_of(proba, a["bands"]),
        "score_basis": "model",
        "score_basis_note": note,
        "признаки_изменены": changed,
        "изменено": shifts,
        "записано": was,
        "флаг_стажа_сменился": new_flag,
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
