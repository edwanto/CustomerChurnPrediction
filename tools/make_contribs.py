# -*- coding: utf-8 -*-
"""Вклады признаков: SHAP в лог-шансах плюс эффект в вероятности.

    python tools/make_contribs.py              # сухой прогон
    python tools/make_contribs.py --write      # записать data/processed/contribs.parquet

ЧТО СЧИТАЕТСЯ
-------------
1. вклад — SHAP. TreeExplainer по каждому из пяти оценщиков калибратора,
   агрегация по группам суммой. Единица — лог-шансы базовой модели
   (decision_function). Аддитивен: сумма вкладов плюс база равна баллу
   с точностью 1e-13.

2. эффект — доля вероятности. Сколько риска пришло от группы:

       балл_без        = сырой_балл - SHAP_группы
       вероятность_без = калибратор(балл_без)
       эффект          = вероятность_клиента - вероятность_без

   По каждому из пяти оценщиков отдельно, потом усреднение: калибратор
   нелинеен, среднее от калибровок не равно калибровке среднего.

КАКАЯ КОЛОНКА ДЛЯ ЧЕГО
----------------------
вклад  — нулей 0.0%, читается машиной и отсортировывается по модулю.
         Карточка клиента показывает именно его: main.py берёт top-8 по
         abs(вклад). Складывать вклады можно, но в лог-шансах: +1.0
         означает шансы выше в e раз, а не плюс один процент.

эффект — нулей 82.0%: изотонная кривая ступенчата, и внутри ступени сдвиг
         балла не меняет вероятность. Величину нельзя ставить первой
         колонкой карточки, но в отчёте она незаменима: "tenure даёт
         +0.15 риска" — это то, что понятно человеку.

ПОЧЕМУ ЭФФЕКТ БЫВАЕТ РОВНО НУЛЕВЫМ
-----------------------------------
  A. вклад группы уже ноль — сдвигать нечего;
  B. сдвиг внутри плоской ступени изотонной: cal(x) == cal(x - S);
  C. сдвиг ушёл за край кривой — sklearn обрезает значения вне
     [X_min_, X_max_] (out_of_bounds="clip").
Счётчики непересекающиеся и в сумме дают число нулевых эффектов ровно.
Пары, у которых сдвиг за краем, но эффект всё же ненулевой, считаются
отдельно: обрезка только занижает эффект, никогда не завышает.

ПРАВИЛЬНЫЙ ИНВАРИАНТ ЗНАКА
--------------------------
Изотонная регрессия монотонна, значит для любой пары

    sign(cal(x) - cal(x - S)) == sign(S)

Вклад и эффект обязаны иметь ОДИН знак, а не быть неотрицательными:
вклад группы часто отрицателен (признак снижает риск), и тогда эффект
отрицателен по построению. Проверка формулируется через произведение:

    effect_each * S < -tol   ->  знаки противоположны  ->  сбой

ЧЕГО СКРИПТ НЕ ДЕЛАЕТ
---------------------
Не обучает модель, не трогает scores.parquet, quality.json, thresholds.csv,
features_dedup.parquet. Пишет только data/processed/contribs.parquet,
и только с --write. Прежний файл убирается в docs/archive.

ИСТОРИЯ ОШИБОК
--------------
v1  окклюзия, 26 одиночных групп. Сумма вкладов имела знак, обратный
    полному сдвигу. Метод заменён на SHAP.
v2  кластеры по префиксу "tenure_": не совпал с голым "tenure", кластер
    распался, печаталось "21 группа" вместо "18".
v3  кластеры перечислены именами: пропущено подчёркивание в
    order_amount_hike_fromlast_year.
v4  кластеры собираются подстрокой из feats.json: опечататься негде.
v5  эффект через калибратор; проверка сравнивала вероятность ДО
    калибровки с вероятностью ПОСЛЕ и падала при любых данных.
v6  проверка знака по среднему вкладу вместо каждого оценщика; нулевые
    эффекты без разбора причин; уровень отсчёта как одно число.
v7  проверка требовала неотрицательности эффекта, хотя вклады бывают
    отрицательными. Остановка на 49% пар, посчитанных верно.
v8  счётчики причин нулей печатались противоречиво: сумма не совпадала
    с числом нулевых эффектов на единицу, и рядом стояла фраза, которая
    это объясняла неправильно. Теперь четыре непересекающихся вида,
    проверка суммы в коде, и отдельно число клиентов без единого
    ненулевого эффекта.

Урок: девять провалов, из них восемь — в проверках и подписях, ни один
в математике.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.special import expit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"

MODEL_PATH = MODELS / "hgb_final.joblib"
FEATS_PATH = MODELS / "feats.json"
FEATURES_PATH = PROC / "features_dedup.parquet"
OUT = PROC / "contribs.parquet"

# One-hot блоки: внутри ровно один флаг из N, по одному менять нельзя.
BLOCK_PREFIXES = ("dev_", "pay_", "cat_", "marital_")

# Кластеры по подстроке: "tenure" должен находиться и в flag_tenure_new,
# и в tenure_is_null, и в самом tenure.
CLUSTER_STEMS = (
    "tenure",
    "hour_spend_on_app",
    "order_count",
    "coupon_used",
    "warehouse_to_home",
    "order_amount_hike",
)

CHUNK = 400
TOL = 1e-6          # аддитивность
TOL_CAL = 1e-9      # воспроизведение калибратора
TOL_SHAP = 1e-10    # "вклад равен нулю"
TOL_EFF = 1e-12     # "эффект равен нулю"


def title(t: str) -> None:
    print("\n" + t)
    print("=" * len(t))


def show(s: str) -> str:
    """Имя с длиной и кодами символов: невидимые различия видны."""
    codes = " ".join(f"{ord(c):04x}" for c in s)
    return f"{s!r} (длина {len(s)}, коды {codes})"


def build_groups(feats: list[str]) -> list[dict]:
    """Блоки по префиксу, кластеры по подстроке, остальное одиночными."""
    fset = set(feats)
    used: set[str] = set()
    groups: list[dict] = []

    for p in BLOCK_PREFIXES:
        cols = sorted(f for f in feats if f.startswith(p))
        if len(cols) < 2:
            raise SystemExit(f"блок {p}: найдено {len(cols)} полей {cols}, "
                             f"для one-hot нужно минимум два")
        groups.append({"name": p + "*", "kind": "block", "cols": cols})
        used.update(cols)

    for stem in CLUSTER_STEMS:
        cols = sorted(f for f in feats if stem in f)
        if len(cols) < 2:
            close = [f for f in feats if stem[:8] in f]
            print(f"\nкластер {stem}: найдено {len(cols)} полей")
            print(f"похожие имена ({len(close)}):")
            for f in close:
                print(f"    {show(f)}")
            raise SystemExit(f"кластер {stem} собрать нельзя")
        clash = sorted(c for c in cols if c in used)
        if clash:
            raise SystemExit(f"кластер {stem}: поля {clash} уже заняты блоком")
        groups.append({"name": stem + "_*", "kind": "cluster", "cols": cols})
        used.update(cols)

    for f in sorted(feats):
        if f not in used:
            groups.append({"name": f, "kind": "single", "cols": [f]})

    covered = sorted(c for g in groups for c in g["cols"])
    if covered != sorted(feats):
        raise SystemExit(
            f"покрытие не совпало: лишние {sorted(set(covered) - fset)}, "
            f"потеряны {sorted(fset - set(covered))}, "
            f"дубли {sorted({c for c in covered if covered.count(c) > 1})}")

    return groups


def unwrap(model):
    """Оценщик, его калибратор и обёртка целиком.

    Обёртка нужна, чтобы проверить калибровку: она делает ровно
    cal.predict(decision_function). Сравнение с predict_proba базовой
    модели сравнивает вероятность после калибровки с вероятностью до неё.
    """
    ccs = getattr(model, "calibrated_classifiers_", None)
    if ccs is None:
        raise SystemExit("артефакт не CalibratedClassifierCV")
    pairs = []
    for cc in ccs:
        est = getattr(cc, "estimator", None) or getattr(cc, "base_estimator", None)
        if est is None:
            raise SystemExit("не нашёл базовый оценщик в калибраторе")
        cal = getattr(cc, "calibrators", None)
        pairs.append({"est": est, "cal": cal[0] if cal else None, "cc": cc})
    return pairs


def calibrator_arg(pair: dict, X: pd.DataFrame) -> str:
    """Что калибратор принимает: сырой балл или вероятность."""
    est, cal, cc = pair["est"], pair["cal"], pair["cc"]
    d = np.ravel(est.decision_function(X))
    p = cc.predict_proba(X)[:, 1]

    if cal is None:
        if float(np.abs(expit(d) - p).max()) > TOL_CAL:
            raise SystemExit("нет калибратора, но p не равна sigma(d)")
        return "raw"

    err_d = float(np.abs(np.ravel(cal.predict(d)) - p).max())
    err_s = float(np.abs(np.ravel(cal.predict(expit(d))) - p).max())
    print(f"    cal(балл) {err_d:.2e}   cal(вероятность) {err_s:.2e}")

    if err_d <= TOL_CAL and err_d <= err_s:
        return "raw"
    if err_s <= TOL_CAL:
        return "prob"
    raise SystemExit("калибратор не воспроизводит predict_proba ни от балла, "
                     "ни от вероятности")


def to_prob(pair: dict, x: np.ndarray, arg_kind: str) -> np.ndarray:
    """Вероятность из значения того же вида, что принимает калибратор."""
    cal = pair["cal"]
    if cal is None:
        return expit(x)
    if arg_kind == "raw":
        return np.ravel(cal.predict(x))
    return np.ravel(cal.predict(expit(x)))


def bounds_of(pair: dict):
    """Границы, за которыми калибратор обрезает значение.

    sklearn задаёт out_of_bounds="clip": вне [X_min_, X_max_] вероятность
    прижимается к краю, и эффект перестаёт зависеть от величины сдвига.
    Значения уже в той же единице, что decision_function.
    """
    cal = pair["cal"]
    if cal is None:
        return -np.inf, np.inf
    lo = getattr(cal, "X_min_", None)
    hi = getattr(cal, "X_max_", None)
    if lo is None or hi is None:
        return -np.inf, np.inf
    return float(np.ravel(lo)[0]), float(np.ravel(hi)[0])


def check_monotone(pair: dict, lo: float, hi: float) -> float:
    """Монотонность калибратора проверяется, а не предполагается.

    Весь вывод о знаке эффекта держится на том, что cal не убывает.
    Если найдётся убывающий участок, величины останутся правдоподобными,
    а рассуждение о знаке — ложным.
    """
    cal = pair["cal"]
    if cal is None:
        return 0.0
    if not np.isfinite(lo) or not np.isfinite(hi):
        return 0.0
    grid = np.linspace(lo, hi, 4001)
    return float(np.min(np.diff(np.ravel(cal.predict(grid)))))


def shap_all(pairs, X: pd.DataFrame):
    """Вклады и базовые значения по каждому оценщику, без усреднения."""
    per = []
    for k, pair in enumerate(pairs, 1):
        expl = shap.TreeExplainer(pair["est"],
                                  feature_perturbation="tree_path_dependent")
        base = float(np.ravel(np.asarray(expl.expected_value))[-1])
        acc = np.zeros((len(X), X.shape[1]))
        for s in range(0, len(X), CHUNK):
            sv = expl.shap_values(X.iloc[s:s + CHUNK])
            if isinstance(sv, list):
                sv = sv[-1] if len(sv) > 1 else sv[0]
            sv = np.asarray(sv, dtype=float)
            if sv.ndim == 3:
                sv = sv[:, :, -1]
            acc[s:s + len(sv)] += sv
        print(f"  оценщик {k}: база {base:+.4f}")
        per.append({"shap": acc, "base": base})
    return per


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    t_start = time.perf_counter()

    title("0. что читаем")

    for p in (MODEL_PATH, FEATS_PATH, FEATURES_PATH):
        if not p.exists():
            print(f"нет файла: {p}")
            return 1

    feats = json.loads(FEATS_PATH.read_text(encoding="utf-8"))
    X = pd.read_parquet(FEATURES_PATH)
    X = X.assign(customer_id=pd.to_numeric(
        X["customer_id"], errors="raise").astype(int))

    absent = [c for c in feats if c not in X.columns]
    if absent:
        print(f"в features_dedup нет признаков: {[show(c) for c in absent]}")
        return 1

    model = joblib.load(MODEL_PATH)
    Xf = X[feats].reset_index(drop=True)
    cid = X["customer_id"].to_numpy()
    n, F = Xf.shape

    print(f"профилей {n}, признаков {F}")
    print(f"модель: {type(model).__name__}, "
          f"ожидает {getattr(model, 'n_features_in_', '—')}")
    print(f"shap {shap.__version__}")

    pairs = unwrap(model)
    K = len(pairs)
    print(f"оценщиков в калибраторе: {K}")
    print(f"типы калибраторов: "
          f"{sorted({type(p['cal']).__name__ if p['cal'] is not None else '—' for p in pairs})}")

    title("1. группы")

    groups = build_groups(feats)
    G = len(groups)
    print(f"групп {G}: блоков "
          f"{sum(1 for g in groups if g['kind'] == 'block')}, кластеров "
          f"{sum(1 for g in groups if g['kind'] == 'cluster')}, одиночных "
          f"{sum(1 for g in groups if g['kind'] == 'single')}")
    print(f"признаков покрыто {sum(len(g['cols']) for g in groups)} из {F}, "
          f"каждый ровно раз")
    print()
    for g in groups:
        tag = {"block": "блок    ", "cluster": "кластер ",
               "single": "одиночный"}[g["kind"]]
        print(f"  {tag} {g['name']:<26} {len(g['cols'])}: {', '.join(g['cols'])}")

    title("2. на что обучен калибратор и монотонен ли он")

    arg_list = []
    for k, pair in enumerate(pairs, 1):
        print(f"  оценщик {k}: {type(pair['cal']).__name__}")
        arg_list.append(calibrator_arg(pair, Xf))
    if len(set(arg_list)) > 1:
        raise SystemExit(f"оценщики используют разные аргументы {set(arg_list)}")
    arg_kind = arg_list[0]
    print(f"\nкалибратор принимает "
          f"{'сырой балл' if arg_kind == 'raw' else 'вероятность'}")

    bounds = [bounds_of(p) for p in pairs]
    print()
    worst_slope = 0.0
    for k, ((lo, hi), pair) in enumerate(zip(bounds, pairs), 1):
        slope = check_monotone(pair, lo, hi)
        worst_slope = min(worst_slope, slope)
        print(f"  оценщик {k}: границы [{lo:+.4f}; {hi:+.4f}], "
              f"мин наклон {slope:+.2e}")
    if worst_slope < -1e-12:
        raise SystemExit(f"калибратор убывает (наклон {worst_slope:+.2e}): "
                         f"вывод о знаке эффекта неприменим")

    title("3. SHAP")

    t0 = time.perf_counter()
    per = shap_all(pairs, Xf)
    print(f"вклады посчитаны за {time.perf_counter() - t0:.1f} с")

    raw = np.array([np.ravel(p["est"].decision_function(Xf)) for p in pairs])
    base_all = np.array([m["base"] for m in per])
    svs = np.array([m["shap"] for m in per])

    err = np.abs(svs.sum(axis=2) + base_all[:, None] - raw)
    print(f"аддитивность по признакам: макс {err.max():.2e}, "
          f"средняя {err.mean():.2e}")
    if err.max() > TOL:
        print(f"ОСТАНОВ: вклады не складываются в балл (порог {TOL:g})")
        return 2

    idx = {f: j for j, f in enumerate(feats)}
    S = np.zeros((K, n, G))
    for gi, g in enumerate(groups):
        S[:, :, gi] = svs[:, :, [idx[c] for c in g["cols"]]].sum(axis=2)

    err_g = np.abs(S.sum(axis=2) + base_all[:, None] - raw)
    print(f"аддитивность по группам:   макс {err_g.max():.2e}")
    if err_g.max() > TOL:
        print("ОСТАНОВ: агрегация по группам потеряла вклад")
        return 3

    n_pos = int((S > TOL_SHAP).sum())
    n_neg = int((S < -TOL_SHAP).sum())
    n_zero = int((np.abs(S) <= TOL_SHAP).sum())
    print(f"\nзнак вклада: положительных {n_pos:,}, отрицательных {n_neg:,}, "
          f"нулевых {n_zero:,} из {S.size:,}")
    print(f"доля отрицательных {n_neg / S.size:.1%}: у этих пар эффект тоже")
    print(f"отрицателен, и это верный знак, а не сбой")

    title("4. вероятности и уровень отсчёта")

    p_client_each = np.array([p["cc"].predict_proba(Xf)[:, 1] for p in pairs])
    p_client = p_client_each.mean(axis=0)

    chk = float(np.abs(p_client - model.predict_proba(Xf)[:, 1]).max())
    print(f"сверка с артефактом: макс |среднее по оценщикам - model| = {chk:.2e}")
    if chk > TOL_CAL:
        print("ОСТАНОВ: усреднение оценщиков не воспроизводит артефакт")
        return 4

    print(f"вероятность артефакта: мин {p_client.min():.4f}, "
          f"макс {p_client.max():.4f}, среднее {p_client.mean():.4f}")

    p_base_each = np.array([to_prob(p, np.array([b]), arg_kind)[0]
                            for p, b in zip(pairs, base_all)])
    p_base = float(p_base_each.mean())
    print(f"\nуровень отсчёта по оценщикам: "
          f"{', '.join(f'{v:.4f}' for v in p_base_each)}")
    print(f"  разброс {p_base_each.min():.4f} .. {p_base_each.max():.4f}, "
          f"среднее {p_base:.4f}")
    print(f"средняя вероятность канона: {p_client.mean():.4f}")
    if p_base_each.max() - p_base_each.min() > 0.02:
        print("  калибровки расходятся на базе: уровень отсчёта записан")
        print("  средним, точной точкой он не является")

    title("5. эффект группы в вероятности")

    t0 = time.perf_counter()
    p_without_each = np.zeros((K, n, G))
    for gi in range(G):
        for k, pair in enumerate(pairs):
            p_without_each[k, :, gi] = to_prob(pair, raw[k] - S[k, :, gi],
                                               arg_kind)
    p_without = p_without_each.mean(axis=0)
    effect_each = p_client_each[:, :, None] - p_without_each
    effect = effect_each.mean(axis=0)
    print(f"эффекты посчитаны за {time.perf_counter() - t0:.1f} с")

    # Инвариант: вклад и эффект одного знака. Произведение отрицательно
    # только при противоположных знаках; в нуле оно даёт ноль, что
    # нарушением не является — сдвигать нечего.
    prod = effect_each * S
    bad = prod < -1e-12
    print(f"знак вклада совпадает со знаком эффекта: "
          f"{(~bad).sum() / bad.size:.4%}")
    if bad.any():
        print(f"ОСТАНОВ: {int(bad.sum())} пар с противоположными знаками")
        k_, r_, g_ = np.where(bad)
        for j in range(min(3, len(k_))):
            print(f"  оценщик {k_[j] + 1}, клиент {int(cid[r_[j]])}, "
                  f"группа {groups[g_[j]]['name']}: "
                  f"вклад {S[k_[j], r_[j], g_[j]]:+.4f}, "
                  f"эффект {effect_each[k_[j], r_[j], g_[j]]:+.3e}")
        return 5

    total = p_client - p_base
    suma = effect.sum(axis=1)
    print(f"\nполный сдвиг от базы до клиента, среднее: {total.mean():+.4f}")
    print(f"сумма эффектов, среднее:                  {suma.mean():+.4f}")
    print(f"расхождение, медиана модуля:              "
          f"{np.median(np.abs(total - suma)):.4f}")
    print("складывать эффекты нельзя: вероятность не аддитивна")

    title("6. почему эффект равен нулю")

    # Четыре непересекающихся вида, в порядке приоритета.
    # A: вклад ноль — сдвигать нечего.
    # C: сдвиг за краем калибратора (до этого проверяется A).
    # B: сдвиг внутри границ, но ступень плоская.
    # D: за краем, а эффект всё же ненулевой — обрезка ослабила, но не
    #    обнулила. В сумму нулей не входит.
    zero_eff = np.abs(effect_each) <= TOL_EFF
    zero_shap = np.abs(S) <= TOL_SHAP

    outside = np.zeros_like(zero_eff)
    for k in range(K):
        lo, hi = bounds[k]
        shifted = raw[k][:, None] - S[k]
        outside[k] = (shifted < lo) | (shifted > hi)

    cnt_a = int(zero_shap.sum())
    cnt_c = int((~zero_shap & outside & zero_eff).sum())
    cnt_b = int((~zero_shap & ~outside & zero_eff).sum())
    cnt_d = int((~zero_shap & outside & ~zero_eff).sum())

    total_zero_eff = int(zero_eff.sum())
    ssum = cnt_a + cnt_b + cnt_c
    if ssum != total_zero_eff:
        print(f"ошибка: A+B+C = {ssum:,}, нулевых эффектов {total_zero_eff:,}")
        return 6

    print(f"пар всего {S.size:,}")
    print(f"  A. вклад уже ноль:              {cnt_a:,}")
    print(f"  B. сдвиг внутри ступени:        {cnt_b:,}")
    print(f"  C. за краем, эффект обнулился:  {cnt_c:,}")
    print(f"  A + B + C = {ssum:,} = нулевых эффектов "
          f"({total_zero_eff:,}), сходится")
    print(f"  D. за краем, эффект не ноль:    {cnt_d:,} "
          f"(обрезка занизила, но не обнулила)")
    print("  A и C — предел метода, B — свойство изотонной кривой.")

    per_nz = (np.abs(effect) > TOL_EFF).sum(axis=1)
    empty = int((per_nz == 0).sum())
    print(f"\nненулевых групп на клиента: медиана {int(np.median(per_nz))}, "
          f"мин {int(per_nz.min())}, макс {int(per_nz.max())}")
    print(f"клиентов без единого ненулевого эффекта: {empty} из {n} "
          f"({empty / n:.1%}) — у них карточка на эффекте была бы пустой")

    top_val = float(p_client.max())
    stepped_rows = np.where(np.isclose(p_client, top_val, atol=1e-9))[0]
    if len(stepped_rows):
        nz = (np.abs(effect[stepped_rows]) > TOL_EFF).sum(axis=1)
        print(f"\nклиентов с баллом {top_val:.4f}: {len(stepped_rows)}")
        print(f"  ненулевых эффектов: медиана {int(np.median(nz))}, "
              f"мин {int(nz.min())}, макс {int(nz.max())}")

    title("7. важность групп")

    mean_s = np.abs(S.mean(axis=0)).mean(axis=0)
    mean_e = np.abs(effect).mean(axis=0)
    order = np.argsort(-mean_s)
    print(f"{'группа':<26} {'|SHAP|':>9} {'|эффект|':>10}")
    for gi in order:
        print(f"{groups[gi]['name']:<26} {mean_s[gi]:>9.4f} {mean_e[gi]:>10.5f}")
    print(f"\nотношение первой ко второй: "
          f"{mean_s[order[0]] / mean_s[order[1]]:.2f}")

    title("8. пример: самый высокий балл")

    top_i = int(np.argmax(p_client))
    s_avg = S.mean(axis=0)
    print(f"клиент {int(cid[top_i])}, вероятность {p_client[top_i]:.4f}")
    for gi in np.argsort(-np.abs(s_avg[top_i]))[:8]:
        print(f"  {groups[gi]['name']:<24} вклад {s_avg[top_i, gi]:+8.4f}   "
              f"без группы {p_without[top_i, gi]:.4f}  "
              f"эффект {effect[top_i, gi]:+.4f}")

    title("9. сборка файла")

    df = pd.DataFrame({
        "customer_id": np.repeat(cid, G),
        "признак": np.tile([g["name"] for g in groups], n),
        "вклад": s_avg.ravel(),
        "вероятность": np.repeat(p_client, G),
        "вероятность_без": p_without.ravel(),
        "эффект": effect.ravel(),
        "единица_вклада": "лог-шансы базовой модели (decision_function)",
        "единица_эффекта": "доля вероятности артефакта",
        "метод": "SHAP TreeExplainer по 5 оценщикам, эффект через калибратор",
        "база": "артефакт, in-sample",
        "уровень_отсчёта": round(p_base, 6),
        "уровень_отсчёта_разброс": round(
            float(p_base_each.max() - p_base_each.min()), 6),
    })

    if len(df) != n * G:
        print(f"ошибка: строк {len(df)}, ожидалось {n * G}")
        return 7
    if df["customer_id"].nunique() != n:
        print("ошибка: не у всех клиентов есть вклады")
        return 8
    if df[["вклад", "эффект", "вероятность_без"]].isna().any().any():
        print("ошибка: пустые значения")
        return 9
    if not np.allclose(df["вероятность"] - df["вероятность_без"],
                       df["эффект"], atol=1e-12):
        print("ошибка: эффект не равен разности вероятностей")
        return 10
    if not (0 < p_base < 1):
        print(f"ошибка: уровень отсчёта {p_base} вне интервала (0, 1)")
        return 11

    print(f"строк {len(df):,}, клиентов {df['customer_id'].nunique()}, "
          f"групп на клиента {len(df) // n}")
    print(f"колонки: {list(df.columns)}")
    print(f"в памяти {df.memory_usage(deep=True).sum() / 1e6:.1f} МБ")

    if not a.write:
        print(f"\nсухой прогон ({time.perf_counter() - t_start:.1f} с). "
              f"файл не записан. запись: --write")
        return 0

    if OUT.exists():
        ARCH = ROOT / "docs" / "archive"
        ARCH.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d_%H-%M")
        dst = ARCH / f"contribs_{stamp}.parquet"
        OUT.replace(dst)
        print(f"прежний файл убран в {dst.relative_to(ROOT)}")

    df.to_parquet(OUT, index=False)
    print(f"\nзаписано: {OUT.relative_to(ROOT)}")
    print("дальше: перезапустить сервис — load_assets кэширует файл")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
