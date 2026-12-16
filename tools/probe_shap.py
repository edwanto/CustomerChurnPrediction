# -*- coding: utf-8 -*-
"""Проба: годятся ли SHAP-вклады для этого артефакта.

    python tools/probe_shap.py

Ничего не пишет на диск. Отвечает на четыре вопроса:

1. Умеет ли shap 0.54.1 объяснять HistGradientBoostingClassifier
   из sklearn (это не sklearn.tree, поддержка отдельная и не гарантирована).
2. Аддитивны ли вклады: сумма по признакам + базовое значение должна
   равняться сырому баллу модели. Если нет — метод не годится, как окклюзия.
3. В какой единице идут числа: логарифм шансов или вероятность.
4. Что выходит по группам и совпадает ли это с тем, что видно в данных.

ПОЧЕМУ ПРОБА, А НЕ СРАЗУ ФАЙЛ
-----------------------------
Окклюзия уже провалилась на измерении: сумма вкладов имела знак, обратный
полному сдвигу (+0.14 против -0.29). Второй раз писать артефакт, не проверив
аддитивность, — повторять ту же ошибку в новой обёртке.

ЧТО ЗНАЧИТ "СЫРОЙ БАЛЛ"
-----------------------
Внутри CalibratedClassifierCV лежит HistGradientBoostingClassifier. Его
decision_function возвращает логарифм шансов (log-odds) — число без
верхней границы, до калибровки. Изотонная калибровка потом сжимает его
в вероятность ступенями. SHAP работает с деревьями и считает вклады
именно в логарифме шансов, до ступеней.

Это важно: в отчёте §10.1 вклады описаны как "в логарифме шансов".
Окклюзия давала вероятность — то есть расходилась с документацией.
SHAP с сырой моделью вернёт то, что обещано.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import shap

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
PROC = ROOT / "data" / "processed"

MODEL_PATH = MODELS / "hgb_final.joblib"
FEATS_PATH = MODELS / "feats.json"
FEATURES_PATH = PROC / "features_dedup.parquet"

# Те же группы, что в make_contribs.py, но собранные по префиксу из feats,
# а не из списка, набранного руками: имя order_amount_hike_fromlast_year
# в прошлой версии не совпало с хардкодом, и кластер распался на два поля.
CLUSTER_PREFIXES = ["tenure_", "hour_spend_on_app", "order_count",
                    "coupon_used", "warehouse_to_home", "order_amount_hike"]
BLOCK_PREFIXES = ["dev_", "pay_", "cat_", "marital_"]

N_PROBE = 50


def title(t: str) -> None:
    print("\n" + t)
    print("=" * len(t))


def build_groups(feats: list[str]) -> list[dict]:
    """Блоки по префиксу, кластеры по префиксу, остальное одиночными."""
    used: set[str] = set()
    groups: list[dict] = []

    def take(name: str, pred) -> None:
        cols = sorted(f for f in feats if f not in used and pred(f))
        if len(cols) > 1:
            groups.append({"name": name, "cols": cols})
            used.update(cols)
        elif cols:
            used.discard(cols[0])  # одиночный член станет отдельной группой

    for p in BLOCK_PREFIXES:
        take(p + "*", lambda f, p=p: f.startswith(p))
    for p in CLUSTER_PREFIXES:
        take(p + "*", lambda f, p=p: f.startswith(p))

    for f in sorted(feats):
        if f not in used:
            groups.append({"name": f, "cols": [f]})
    return groups


def unwrap(model):
    """Достаём базовые оценщики и объекты калибровки из CalibratedClassifierCV."""
    ccs = getattr(model, "calibrated_classifiers_", None)
    if ccs is None:
        raise SystemExit("это не CalibratedClassifierCV — смотри артефакт")

    ests, calibs = [], []
    for cc in ccs:
        est = getattr(cc, "estimator", None)
        if est is None:  # sklearn < 1.2 называл поле base_estimator
            est = getattr(cc, "base_estimator", None)
        if est is None:
            raise SystemExit("не нашёл базовый оценщик в калибраторе")
        ests.append(est)
        cal = getattr(cc, "calibrators", None)
        calibs.append(cal[0] if cal else None)
    return ests, calibs


def main() -> int:
    title("0. окружение")

    for p in (MODEL_PATH, FEATS_PATH, FEATURES_PATH):
        if not p.exists():
            print(f"нет файла: {p}")
            return 1

    print(f"shap {shap.__version__}, sklearn {sklearn.__version__}")

    feats = json.loads(FEATS_PATH.read_text(encoding="utf-8"))
    X = pd.read_parquet(FEATURES_PATH)
    X = X.assign(customer_id=pd.to_numeric(
        X["customer_id"], errors="raise").astype(int))
    Xf = X[feats].reset_index(drop=True)

    model = joblib.load(MODEL_PATH)
    ests, calibs = unwrap(model)
    print(f"профилей {len(Xf)}, признаков {len(feats)}")
    print(f"базовых оценщиков в калибраторе: {len(ests)}")
    print(f"тип базового: {type(ests[0]).__name__}")

    # Сырые баллы: среднее по оценщикам — то, что калибровка видит на входе.
    raw = np.mean([e.decision_function(Xf) for e in ests], axis=0)
    if raw.ndim > 1:
        raw = raw[:, 0]
    print(f"сырой балл: мин {raw.min():+.4f}, макс {raw.max():+.4f}, "
          f"среднее {raw.mean():+.4f}")

    title("1. умеет ли TreeExplainer объяснять HistGradientBoosting")

    Xp = Xf.iloc[:N_PROBE].copy()
    try:
        expl = shap.TreeExplainer(ests[0], feature_perturbation="tree_path_dependent")
        sv = expl.shap_values(Xp)
    except Exception as e:
        print(f"НЕ СМОГ: {type(e).__name__}: {e}")
        print("\nshap не поддерживает HistGradientBoostingClassifier этой версии.")
        print("Дальше либо своя реализация по структуре деревьев, либо смена")
        print("артефакта на модель с pred_contrib (XGBoost, LightGBM).")
        return 2

    if isinstance(sv, list):
        sv = sv[-1] if len(sv) > 1 else sv[0]
    sv = np.asarray(sv, dtype=float)
    if sv.ndim == 3:
        sv = sv[:, :, -1]
    base = expl.expected_value
    base = float(np.asarray(base).ravel()[-1])
    print(f"форма вкладов {sv.shape}, ожидается ({N_PROBE}, {len(feats)})")
    print(f"базовое значение expected_value {base:+.4f}")

    title("2. аддитивность (главная проверка)")

    raw_p = ests[0].decision_function(Xp)
    if raw_p.ndim > 1:
        raw_p = raw_p[:, 0]
    recon = sv.sum(axis=1) + base
    err = np.abs(recon - raw_p)
    print(f"сумма вкладов + базовое      от {recon.min():+.4f} до {recon.max():+.4f}")
    print(f"сырой балл модели            от {raw_p.min():+.4f} до {raw_p.max():+.4f}")
    print(f"максимальная ошибка           {err.max():.2e}")
    print(f"средняя ошибка                {err.mean():.2e}")

    if err.max() > 1e-4:
        print("\nНЕ АДДИТИВНО. Для этого артефакта SHAP в таком виде не годится.")
        return 3
    print("аддитивно: сумма вкладов восстанавливает сырой балл")

    title("3. единица измерения")
    print(f"сырой балл — логарифм шансов, диапазон {raw_p.min():+.3f} .. {raw_p.max():+.3f}")
    print(f"наибольший |вклад| {np.abs(sv).max():.4f}")
    if np.abs(sv).max() > 1.5:
        print("величины крупнее 1.5: это логарифм шансов, а не вероятность")
    print("сравнение с окклюзией некорректно: там была доля вероятности")

    title("4. группы")

    groups = build_groups(feats)
    covered = sorted(c for g in groups for c in g["cols"])
    print(f"групп {len(groups)}, покрыто {len(covered)} из {len(feats)}")
    if covered != sorted(feats):
        print(f"ошибка покрытия: нет {set(feats) - set(covered)}, "
              f"дубли {[c for c in covered if covered.count(c) > 1]}")
        return 4

    idx = {f: j for j, f in enumerate(feats)}
    G = np.zeros((len(Xp), len(groups)))
    for gi, g in enumerate(groups):
        G[:, gi] = sv[:, [idx[c] for c in g["cols"]]].sum(axis=1)

    mean_abs = np.abs(G).mean(axis=0)
    order = np.argsort(-mean_abs)
    print("\nпо среднему |вкладу|, логарифм шансов:")
    for gi in order[:10]:
        print(f"  {groups[gi]['name']:<26} {mean_abs[gi]:.4f}")

    top, second = mean_abs[order[0]], mean_abs[order[1]]
    print(f"\nотношение первой группы ко второй: {top / second:.2f}")
    if top / second > 3:
        print("разрыв больше 3x сохраняется и в SHAP — значит это свойство модели,")
        print("а не артефакт метода. tenure действительно ведёт.")
    else:
        print("в SHAP разрыв умеренный: прежние 0.3747 у tenure были порождены")
        print("ступенями изотонной калибровки, а не вкладом признака.")

    zero = float((np.abs(G) < 1e-9).mean())
    print(f"\nнулевых групповых вкладов: {zero:.1%}")

    title("5. один клиент подробно")
    c0 = 0
    print(f"клиент {int(X['customer_id'].iloc[c0])}")
    print(f"  сырой балл {raw_p[c0]:+.4f}, база {base:+.4f}")
    print(f"  вероятность после калибровки "
          f"{float(model.predict_proba(Xf.iloc[[c0]])[:, 1][0]):.4f}")
    for gi in np.argsort(-np.abs(G[c0]))[:6]:
        print(f"  {groups[gi]['name']:<26} {G[c0, gi]:+.4f}")

    title("итог")
    print("годен: аддитивно, единица — логарифм шансов, группы собраны по префиксу")
    print("следующий шаг: скрипт, который пишет contribs.parquet на всех 2006")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
