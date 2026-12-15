# -*- coding: utf-8 -*-
"""Подбор гиперпараметров (пункт 3.2): четыре модели, CV и парные сравнения.

    python tools/tune_models.py --check    # только проверить данные
    python tools/tune_models.py --quick    # узкая сетка, 5 фолдов
    python tools/tune_models.py            # полная сетка, 15 фолдов

Данные: data/processed/features_dedup.parquet — 2006 строк, одна на профиль
CORE. 367 ушедших (0.1830): это тот же набор, на котором измерен AP 0.8582.

Что делает:
  1. контроль — HGB по умолчанию при 15 фолдах, сверка с 0.8582;
  2. GridSearchCV по четырём сеткам, метрика AP по вероятностям;
  3. по фолдам сохраняются ОЦЕНКИ КАЖДОЙ МОДЕЛИ, а не только средние;
  4. парные сравнения с контролем: разница по фолдам, знаковый тест,
     и бутстрэп по профилям на внефолдовых предсказаниях.

Зачем пункты 3-4: сетка перебрала 38 конфигураций на одних и тех же фолдах,
поэтому максимум завышен — порядка +2 ошибки среднего. Отрыв победителя
от эталона такого же размера сам по себе ничего не доказывает. Парное
сравнение на одних сплитах (и тем более на одних профилях) точнее, потому
что общая изменчивость выборки в разнице сокращается.

ВАЖНО: метки churn в features_dedup нет (есть только churn_proba).
Метка подтягивается из data/raw/*.xlsx (лист E Comm) или mart.churn_labels.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FEATURES = ROOT / "data" / "processed" / "features_dedup.parquet"
OUT_CSV = ROOT / "docs" / "tuning_results.csv"
OUT_PAIR = ROOT / "docs" / "tuning_pairs.csv"

# 13 полей вне ядра CORE (37 признаков − 13 = 24)
CORE_DROP = [
    "tenure", "tenure_is_null", "flag_tenure_new", "flag_tenure_loyal",
    "day_since_last_order", "order_amount_hike_fromlast_year",
    "order_count", "coupon_used", "hour_spend_on_app", "warehouse_to_home",
    "number_of_device_registered", "number_of_address", "cashback_amount",
]

EXPECTED_ROWS = 2006
EXPECTED_POS = 367
EXPECTED_GROUPS = 2006
REFERENCE_AP = 0.8582
REFERENCE_CI = (0.8441, 0.8724)


# --------------------------------------------------------------- загрузка
def resolve_features() -> Path:
    """Настоящий путь к parquet; .txt-копия — только запасной вариант."""
    if FEATURES.exists():
        return FEATURES
    twins = sorted((ROOT / "data" / "processed").glob("features_dedup*"))
    if twins:
        print(f"ВНИМАНИЕ: нет {FEATURES.name}, беру {twins[0].name}")
        return twins[0]
    raise SystemExit(
        f"НЕТ ФАЙЛА: {FEATURES}\n"
        f"  в {FEATURES.parent} найдено: "
        f"{[p.name for p in (ROOT / 'data' / 'processed').glob('*')] or 'ничего'}"
    )


def load_features() -> pd.DataFrame:
    path = resolve_features()
    df = pd.read_parquet(path)
    print(f"файл:     {path.name}")
    print(f"признаки: {df.shape[0]} строк × {df.shape[1]} колонок")
    return df


def load_labels(df: pd.DataFrame) -> pd.Series:
    """Метка churn по customer_id: сначала Excel, потом база."""
    for path in sorted((ROOT / "data" / "raw").glob("*.xlsx")):
        try:
            sheets = pd.ExcelFile(path).sheet_names
        except Exception as exc:  # noqa: BLE001
            print(f"  {path.name}: не открылся ({str(exc)[:80]})")
            continue
        sheet = next((s for s in sheets if "comm" in s.lower()), None)
        if sheet is None:
            print(f"  {path.name}: нет листа E Comm (есть {sheets[:4]})")
            continue
        try:
            src = pd.read_excel(path, sheet_name=sheet)
        except Exception as exc:  # noqa: BLE001
            print(f"  {path.name}[{sheet}]: не прочитался ({str(exc)[:80]})")
            continue

        col_id = next((c for c in src.columns if str(c).lower() == "customerid"), None)
        col_y = next((c for c in src.columns if str(c).lower() == "churn"), None)
        if col_id is None or col_y is None:
            print(f"  {path.name}[{sheet}]: нет CustomerID/Churn "
                  f"(колонки: {list(src.columns)[:6]}...)")
            continue

        src = src[[col_id, col_y]].rename(columns={col_id: "cid", col_y: "y"})
        src = src.dropna(subset=["cid", "y"])

        clash = src.groupby("cid")["y"].nunique()
        n_clash = int((clash > 1).sum())
        if n_clash:
            print(f"  ВНИМАНИЕ: {n_clash} клиентов с разными метками — "
                  f"беру первое вхождение")
        src = src.drop_duplicates(subset=["cid"], keep="first")

        m = df[["customer_id"]].merge(src, left_on="customer_id",
                                      right_on="cid", how="left")
        miss = int(m["y"].isna().sum())
        if miss == len(m):
            print(f"  {path.name}[{sheet}]: ни один customer_id не совпал")
            continue
        print(f"метка:    {path.name} [{sheet}], строк {len(src)}, "
              f"не найдено для {miss}")
        return m["y"].astype("float64")

    try:
        from sqlalchemy import text
        try:
            from src.utils.db import get_engine  # type: ignore
            engine = get_engine()
        except Exception:  # noqa: BLE001
            import os
            from sqlalchemy import create_engine
            url = (f"postgresql+psycopg2://{os.environ.get('POSTGRES_USER')}:"
                   f"{os.environ.get('POSTGRES_PASSWORD')}@"
                   f"{os.environ.get('POSTGRES_HOST', 'localhost')}:"
                   f"{os.environ.get('POSTGRES_PORT', '5432')}/"
                   f"{os.environ.get('POSTGRES_DB')}")
            engine = create_engine(url)
        with engine.connect() as conn:
            lab = pd.read_sql(text("SELECT customer_id, churn "
                                   "FROM mart.churn_labels"), conn)
        m = df[["customer_id"]].merge(lab, on="customer_id", how="left")
        print(f"метка:    mart.churn_labels, не найдено для "
              f"{int(m['churn'].isna().sum())}")
        return m["churn"].astype("float64")
    except Exception as exc:  # noqa: BLE001
        print(f"  база: не вышло ({str(exc)[:100]})")

    raise SystemExit(
        "\nМетку churn взять неоткуда.\n"
        "  features_dedup содержит только признаки и churn_proba.\n"
        "  Положите сырой файл в data/raw/*.xlsx (лист E Comm)\n"
        "  или поднимите базу с mart.churn_labels."
    )


def check_groups(df: pd.DataFrame) -> None:
    core = [c for c in df.columns
            if c not in CORE_DROP and c not in ("customer_id", "churn_proba")]
    print(f"ядро CORE: {len(core)} признаков (ожидалось 24)")
    if len(core) != 24:
        print("  ВНИМАНИЕ: ядро не 24 — проверьте CORE_DROP")
    n = df[core].astype(str).agg("|".join, axis=1).nunique()
    mark = "OK" if n == EXPECTED_GROUPS else f"ЖДЁМ {EXPECTED_GROUPS}"
    print(f"профилей: {n}  {mark}")
    if n != len(df):
        print(f"  ВНИМАНИЕ: профилей {n}, строк {len(df)} — близнецы не схлопнуты")
    print("  группы не используются: в этом файле каждый профиль — одна строка")


# ------------------------------------------------------------------ сетки
def grids(quick: bool) -> dict:
    from sklearn.ensemble import (ExtraTreesClassifier,
                                  HistGradientBoostingClassifier,
                                  RandomForestClassifier)
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if quick:
        return {
            "logreg": (
                Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler()),
                          ("clf", LogisticRegression(max_iter=2000))]),
                {"clf__C": [0.1, 1.0]},
            ),
            "hgb": (HistGradientBoostingClassifier(random_state=0),
                    {"learning_rate": [0.1], "max_leaf_nodes": [31]}),
            "rf": (RandomForestClassifier(n_estimators=100, n_jobs=-1,
                                          random_state=0),
                   {"max_depth": [None, 12]}),
            "et": (ExtraTreesClassifier(n_estimators=100, n_jobs=-1,
                                        random_state=0),
                   {"max_depth": [None, 12]}),
        }

    return {
        "logreg": (
            Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=3000))]),
            {"clf__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "hgb": (
            HistGradientBoostingClassifier(random_state=0),
            {"learning_rate": [0.05, 0.1],
             "max_leaf_nodes": [15, 31],
             "min_samples_leaf": [20, 50],
             "l2_regularization": [0.0, 1.0]},
        ),
        "rf": (
            RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                   random_state=0),
            {"max_depth": [None, 8, 16],
             "min_samples_leaf": [1, 5, 20]},
        ),
        "et": (
            ExtraTreesClassifier(n_estimators=300, n_jobs=-1, random_state=0),
            {"max_depth": [None, 8, 16],
             "min_samples_leaf": [1, 5, 20]},
        ),
    }


def make_ap_scorer():
    """AP требует вероятностей: на классах 0/1 это уже другое число."""
    from sklearn.metrics import average_precision_score, make_scorer
    try:
        return make_scorer(average_precision_score,
                           response_method="predict_proba")
    except TypeError:  # sklearn < 1.4
        return make_scorer(average_precision_score, needs_proba=True)


# ------------------------------------------------------- парные сравнения
def fold_scores_from_cv(cv_results: dict, best_index: int,
                        n_folds: int) -> np.ndarray:
    """Оценки лучшей конфигурации по фолдам — прямо из GridSearchCV."""
    return np.array([cv_results[f"split{i}_test_score"][best_index]
                     for i in range(n_folds)], dtype=float)


def boot_folds(diff: np.ndarray, n_boot: int, seed: int = 0) -> tuple:
    """Бутстрэп по фолдам: пересобираем сами фолды, разница парная."""
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def boot_samples(proba_a: np.ndarray, proba_b: np.ndarray, y: np.ndarray,
                 n_boot: int, seed: int = 0) -> tuple:
    """Бутстрэп по профилям на внефолдовых предсказаниях.

    Самый узкий из трёх интервалов, потому что оба предсказания посчитаны
    на одних и тех же людях: разница берётся по каждому профилю.
    """
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yy = y[idx]
        if yy.min() == yy.max():  # пересборка без обоих классов — AP не определён
            diffs[b] = np.nan
            continue
        diffs[b] = (average_precision_score(yy, proba_a[idx])
                    - average_precision_score(yy, proba_b[idx]))
    diffs = diffs[~np.isnan(diffs)]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi), float((diffs > 0).mean()), len(diffs)


def sign_test(diff: np.ndarray) -> tuple:
    """Знаковый тест: в скольких фолдах модель выше и насколько это случайно."""
    wins = int((diff > 0).sum())
    ties = int((diff == 0).sum())
    n_eff = len(diff) - ties
    if n_eff == 0:
        return wins, len(diff), float("nan")
    try:
        from scipy.stats import binomtest
        p = float(binomtest(wins, n_eff, 0.5).pvalue)
    except Exception:  # noqa: BLE001
        p = float("nan")
    return wins, len(diff), p


# ------------------------------------------------------------------- прогон
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="узкая сетка, 5 фолдов")
    ap.add_argument("--check", action="store_true", help="только данные")
    ap.add_argument("--folds", type=int, default=15,
                    help="число фолдов (15 = как в эталоне 0.8582)")
    ap.add_argument("--boot", type=int, default=2000, help="пересборок бутстрэпа")
    a = ap.parse_args()

    df = load_features()
    y = load_labels(df)

    ok = y.notna()
    if not ok.all():
        print(f"отбрасываю {int((~ok).sum())} строк без метки")
        df = df[ok].reset_index(drop=True)
        y = y[ok].reset_index(drop=True)

    if len(df) != EXPECTED_ROWS:
        print(f"  ВНИМАНИЕ: строк {len(df)}, ожидалось {EXPECTED_ROWS}")
    print(f"уходов:   {int(y.sum())} из {len(y)} ({y.mean():.4f})")
    if int(y.sum()) != EXPECTED_POS:
        print(f"  ВНИМАНИЕ: позитивов {int(y.sum())}, ожидалось {EXPECTED_POS}")
    if not set(np.unique(y)).issubset({0.0, 1.0}):
        raise SystemExit(f"метка не бинарная: {sorted(set(np.unique(y)))[:6]}")

    feats = [c for c in df.columns if c not in ("customer_id", "churn_proba")]
    print(f"в модели: {len(feats)} признаков")
    if len(feats) != 37:
        print(f"  ВНИМАНИЕ: ожидалось 37, получено {len(feats)}")

    check_groups(df)

    if a.check:
        print("\nпроверка пройдена, обучение не запускалось")
        return 0

    from sklearn.base import clone
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                         cross_val_predict)
    import sklearn

    folds = 5 if a.quick else a.folds
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    print(f"\nsklearn {sklearn.__version__}, "
          f"StratifiedKFold({folds}, shuffle, seed=0)")
    print(f"в фолде ~{len(df) // folds} строк, ~{int(y.sum()) // folds} ушедших\n")

    X, y_int = df[feats], y.astype(int)
    scorer = make_ap_scorer()
    rows, per_fold, oof = [], {}, {}

    # --- 1. контроль: HGB по умолчанию ---
    base_est = HistGradientBoostingClassifier(random_state=0)
    t0 = time.perf_counter()
    res = GridSearchCV(base_est, {}, scoring=scorer, cv=cv,
                       n_jobs=1, error_score="raise", refit=False)
    res.fit(X, y_int)
    dt = time.perf_counter() - t0
    b_fold = fold_scores_from_cv(res.cv_results_, 0, folds)
    per_fold["hgb_default"] = b_fold
    b_mean = float(b_fold.mean())
    lo, hi = REFERENCE_CI
    inside = lo <= b_mean <= hi
    print(f"контроль: HGB по умолчанию → AP {b_mean:.4f} ± {b_fold.std():.4f} "
          f"за {dt:.1f} с")
    print(f"          эталон {(REFERENCE_AP):.4f} [{lo}; {hi}] — "
          f"{'попадает в ДИ, схема воспроизводится' if inside else 'ВНЕ ДИ, схема расходится'}\n")
    rows.append({"model": "hgb_default", "params": "{}",
                 "cv_ap_mean": round(b_mean, 4),
                 "cv_ap_std": round(float(b_fold.std()), 4),
                 "fit_seconds": round(dt, 1)})

    # --- 2. сетки ---
    best_est = {}
    for name, (est, grid) in grids(a.quick).items():
        n = int(np.prod([len(v) for v in grid.values()]))
        print(f"--- {name}: {n} комбинаций × {folds} фолдов = {n * folds} обучений")
        t0 = time.perf_counter()
        gs = GridSearchCV(est, grid, scoring=scorer, cv=cv,
                          n_jobs=1, error_score="raise", refit=False)
        gs.fit(X, y_int)
        dt = time.perf_counter() - t0
        i = int(gs.best_index_)
        fold = fold_scores_from_cv(gs.cv_results_, i, folds)
        per_fold[name] = fold
        best_est[name] = clone(est).set_params(**gs.best_params_)
        rows.append({
            "model": name,
            "params": json.dumps({k.replace("clf__", ""): v
                                  for k, v in gs.best_params_.items()},
                                 ensure_ascii=False),
            "cv_ap_mean": round(float(fold.mean()), 4),
            "cv_ap_std": round(float(fold.std()), 4),
            "fit_seconds": round(dt, 1),
        })
        print(f"    лучшее AP {rows[-1]['cv_ap_mean']:.4f} "
              f"± {rows[-1]['cv_ap_std']:.4f} за {dt:.1f} с\n")

    res_df = pd.DataFrame(rows).sort_values("cv_ap_mean", ascending=False)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print("=" * 78)
    print(f"{'модель':<14}{'CV AP':>8}{'±':>8}{'с':>9}   параметры")
    print("=" * 78)
    for _, r in res_df.iterrows():
        print(f"{r['model']:<14}{r['cv_ap_mean']:>8.4f}{r['cv_ap_std']:>8.4f}"
              f"{r['fit_seconds']:>9.1f}   {r['params']}")
    print("=" * 78)

    # --- 3. внефолдовые предсказания для бутстрэпа ---
    print(f"\nвнефолдовые предсказания на тех же {folds} сплитах...")
    t0 = time.perf_counter()
    oof["hgb_default"] = cross_val_predict(
        HistGradientBoostingClassifier(random_state=0), X, y_int, cv=cv,
        method="predict_proba", n_jobs=1)[:, 1]
    for name, est in best_est.items():
        oof[name] = cross_val_predict(est, X, y_int, cv=cv,
                                      method="predict_proba", n_jobs=1)[:, 1]
        print(f"  {name} готов")
    print(f"  всего {time.perf_counter() - t0:.1f} с; "
          f"AP каждого на всех строках:")
    for name in oof:
        print(f"    {name:<12}{average_precision_score(y_int, oof[name]):.4f}")

    # --- 4. парные сравнения с контролем ---
    print("\n" + "=" * 78)
    print(f"парные сравнения с HGB по умолчанию, те же {folds} фолдов")
    print("=" * 78)
    print(f"{'модель':<12}{'Δ AP':>9}{'ДИ 95% по фолдам':>24}"
          f"{'лучше':>9}{'p':>8}")
    pair_rows = []
    for name, fold in per_fold.items():
        if name == "hgb_default":
            continue
        d = fold - b_fold
        d_mean = float(d.mean())
        f_lo, f_hi = boot_folds(d, a.boot)
        wins, n_f, p = sign_test(d)
        print(f"{name:<12}{d_mean:>+9.4f}"
              f"{f'[{f_lo:+.4f}; {f_hi:+.4f}]':>24}"
              f"{f'{wins}/{n_f}':>9}{p:>8.3f}")
        pair_rows.append({"pair": f"{name} - hgb_default",
                          "source": "folds",
                          "delta_ap": round(d_mean, 4),
                          "ci_lo": round(f_lo, 4), "ci_hi": round(f_hi, 4),
                          "wins": f"{wins}/{n_f}",
                          "p_or_positive": round(p, 4)})

    print("\n" + "=" * 78)
    print(f"бутстрэп по профилям на внефолдовых предсказаниях "
          f"({a.boot} пересборок)")
    print("=" * 78)
    print(f"{'модель':<12}{'Δ AP':>9}{'ДИ 95%':>24}{'P(Δ>0)':>10}")
    for name, proba in oof.items():
        if name == "hgb_default":
            continue
        d_mean = float(average_precision_score(y_int, proba)
                       - average_precision_score(y_int, oof["hgb_default"]))
        s_lo, s_hi, pos, used = boot_samples(proba, oof["hgb_default"], y_int,
                                             a.boot)
        print(f"{name:<12}{d_mean:>+9.4f}"
              f"{f'[{s_lo:+.4f}; {s_hi:+.4f}]':>24}{pos:>10.3f}")
        pair_rows.append({"pair": f"{name} - hgb_default",
                          "source": "samples",
                          "delta_ap": round(d_mean, 4),
                          "ci_lo": round(s_lo, 4), "ci_hi": round(s_hi, 4),
                          "wins": "",
                          "p_or_positive": round(pos, 4)})

    pd.DataFrame(pair_rows).to_csv(OUT_PAIR, index=False, encoding="utf-8-sig")

    # --- 5. вывод по существу ---
    best_name = res_df.iloc[0]["model"]
    best_ap = float(res_df.iloc[0]["cv_ap_mean"])
    print("\n" + "-" * 78)
    print(f"победитель сетки: {best_name} — {best_ap:.4f} "
          f"(эталон {REFERENCE_AP:.4f}, разница {best_ap - REFERENCE_AP:+.4f})")
    if best_name in per_fold and best_name != "hgb_default":
        prow = [r for r in pair_rows
                if r["pair"].startswith(best_name) and r["source"] == "samples"]
        if prow:
            r = prow[0]
            verdict = ("ДИ не накрывает ноль — отрыв устойчив"
                       if r["ci_lo"] > 0 else
                       "ДИ накрывает ноль — отрыв не доказан")
            print(f"  бутстрэп по профилям: {r['delta_ap']:+.4f} "
                  f"[{r['ci_lo']:+.4f}; {r['ci_hi']:+.4f}] → {verdict}")
    print(f"  конфигураций перебрано: {sum(len(v[1]) if isinstance(v[1], list) else 0 for v in []) or ''}"
          f"{4 + 16 + 9 + 9 if not a.quick else 7} на одних фолдах,")
    print("  поэтому максимум сетки завышен — верить только парной разнице.")
    print("-" * 78)
    print(f"\nзаписано: {OUT_CSV.relative_to(ROOT)}")
    print(f"          {OUT_PAIR.relative_to(ROOT)}")
    print("\nОговорка: набор тот же, что у эталона (2006 профилей), фолдов столько же.")
    print("Разница в третьем знаке от 0.8582 ожидаема: не известно, был ли")
    print("в эталоне shuffle=True и этот seed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
