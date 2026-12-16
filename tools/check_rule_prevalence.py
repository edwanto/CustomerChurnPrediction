# -*- coding: utf-8 -*-
"""Правило схлопывания: меняется метка или качество модели?

    python tools/check_rule_prevalence.py                 # 20 розыгрышей
    python tools/check_rule_prevalence.py --draws 50
    python tools/check_rule_prevalence.py --folds 15

Зачем. Проверка устойчивости дала: min(source_row_num) → AP 0.8591,
max → AP 0.8874, разница +0.0283. Но AP случайного классификатора равна
преваленсу (доле ушедших). Если правило max отбирает в выборку больше
ушедших, AP вырастет механически — без всякого улучшения ранжирования.

Поэтому рядом с AP считаем excess = AP - prevalence: качество СВЕРХ
случайного. Если excess стабилен между правилами, а гуляет только
преваленс, значит правило меняет целевую переменную, а не модель.

Это разные утверждения и разные формулировки в документе:
  «модель ранжирует лучше»  ≠  «в датасете больше ушедших».

Читает features_full.parquet и cleaned.customers (source_row_num).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROC = ROOT / "data" / "processed"
FULL = PROC / "features_full.parquet"
CANON = PROC / "features_dedup.parquet"
OUT_CSV = ROOT / "docs" / "rule_prevalence.csv"
PARAMS_JSON = ROOT / "docs" / "model_params_hgb.json"
PARAMS = json.loads(PARAMS_JSON.read_text(encoding="utf-8")) if PARAMS_JSON.exists() else {}


CORE_DROP = [
    "tenure", "tenure_is_null", "flag_tenure_new", "flag_tenure_loyal",
    "day_since_last_order", "order_amount_hike_fromlast_year",
    "order_count", "coupon_used", "hour_spend_on_app", "warehouse_to_home",
    "number_of_device_registered", "number_of_address", "cashback_amount",
]

NOT_FEATURES = {"customer_id", "churn", "churn_proba", "source_row_num"}

EXPECTED_PROFILES = 2006


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NOT_FEATURES]


def core_cols(cols: list[str]) -> list[str]:
    return [c for c in cols if c not in CORE_DROP]


def core_key(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    return df[cols].astype(str).agg("|".join, axis=1)


def load_source_rows() -> pd.Series:
    from sqlalchemy import text
    from src.utils.db import get_engine
    eng = get_engine()
    with eng.connect() as conn:
        df = pd.read_sql(
            text("select customer_id, source_row_num from cleaned.customers"), conn)
    df["customer_id"] = df["customer_id"].astype(str)
    return df.set_index("customer_id")["source_row_num"]


def pick_one(keys: pd.Series, rank: pd.Series, rule: str,
             rng: np.random.Generator | None = None) -> np.ndarray:
    """По одному представителю на группу: min, max по rank или розыгрыш."""
    if rule == "random":
        if rng is None:
            raise ValueError("для rule='random' нужен rng")
        values = rng.random(len(keys))
    else:
        values = rank.to_numpy(dtype="float64")

    tmp = pd.DataFrame({"g": keys.to_numpy(), "r": values})
    tmp = tmp.sort_values(["g", "r"], kind="mergesort")
    grouped = tmp.groupby("g", sort=False)
    chosen = grouped.head(1) if rule in ("min", "random") else grouped.tail(1)
    return np.sort(chosen.index.to_numpy())


def evaluate(X: pd.DataFrame, y: np.ndarray, folds: int) -> tuple[float, int, float]:
    """Возвращает (AP, число позитивов, преваленс)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    prev = float(y.mean())
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    proba = cross_val_predict(HistGradientBoostingClassifier(random_state=0, **PARAMS),
                              X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    return float(average_precision_score(y, proba)), int(y.sum()), prev


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=20, help="розыгрышей")
    parser.add_argument("--folds", type=int, default=15, help="фолдов")
    args = parser.parse_args()

    if not FULL.exists():
        raise SystemExit(f"НЕТ ФАЙЛА: {FULL}\n"
                         f"  сначала: python tools/export_full_features.py")

    full = pd.read_parquet(FULL)
    full["customer_id"] = full["customer_id"].astype(str)
    if "churn" not in full.columns:
        raise SystemExit("в файле нет колонки churn — преваленс не посчитать")

    print(f"файл: {FULL.name}, {full.shape[0]} строк × {full.shape[1]} колонок")
    n_rows = len(full)
    y_all = full["churn"].astype(int).to_numpy()
    print(f"полный набор: позитивов {int(y_all.sum())} из {n_rows} "
          f"({y_all.mean():.4f})")

    feats = feature_cols(full)
    print(f"признаков: {len(feats)}")

    core = core_cols(feats)
    keys = core_key(full, core)
    n_groups = int(keys.nunique())
    print(f"ядро CORE: {len(core)} признаков, групп {n_groups}")

    rank = full["customer_id"].map(load_source_rows())
    n_no = int(rank.isna().sum())
    print(f"source_row_num: сопоставлено {n_rows - n_no} из {n_rows}")
    if n_no:
        raise SystemExit("не хватает source_row_num — min/max посчитать нельзя")

    # ------------------------------------------------------- правила
    print("\n" + "=" * 78)
    print("детерминированные правила и розыгрыши: AP против преваленса")
    print("=" * 78)
    print(f"{'правило':<12}{'позитивов':>10}{'преваленс':>11}"
          f"{'AP':>9}{'excess':>9}")

    rows = []

    def add(label: str, ap: float, pos: int, prev: float) -> None:
        rows.append({"rule": label, "positives": pos, "prevalence": round(prev, 4),
                     "ap": round(ap, 4), "excess": round(ap - prev, 4)})
        print(f"{label:<12}{pos:>10}{prev:>11.4f}{ap:>9.4f}{ap - prev:>9.4f}")

    for rule in ("min", "max"):
        idx = pick_one(keys, rank, rule)
        y = y_all[idx]
        ap, pos, prev = evaluate(full.loc[idx, feats], y, args.folds)
        add(rule, ap, pos, prev)

    # ------------------------------------------------------- розыгрыши
    print("\nрозыгрыши...")
    rng = np.random.default_rng(2026)
    draws = []
    for i in range(args.draws):
        idx = pick_one(keys, rank, "random", rng)
        y = y_all[idx]
        ap, pos, prev = evaluate(full.loc[idx, feats], y, args.folds)
        draws.append({"rule": f"draw{i + 1:02d}", "positives": pos,
                      "prevalence": round(prev, 4), "ap": round(ap, 4),
                      "excess": round(ap - prev, 4)})
        print(f"  {i + 1:>2}/{args.draws}  позитивов {pos:>4}  "
              f"преваленс {prev:.4f}  AP {ap:.4f}  excess {ap - prev:.4f}")

    d = pd.DataFrame(draws)
    print(f"\n{'розыгрыши':<12}{'':>10}{d['prevalence'].mean():>11.4f}"
          f"{d['ap'].mean():>9.4f}{d['excess'].mean():>9.4f}   (среднее)")
    print(f"{'':<12}{'':>10}{'±' + format(d['prevalence'].std(), '.4f'):>11}"
          f"{'±' + format(d['ap'].std(), '.4f'):>9}"
          f"{'±' + format(d['excess'].std(), '.4f'):>9}   (std)")

    # --------------------------------------------------------- канон
    print("\n" + "=" * 78)
    print("канон: features_dedup")
    print("=" * 78)
    canon_ap = canon_prev = canon_exc = float("nan")
    if CANON.exists():
        canon = pd.read_parquet(CANON)
        canon["customer_id"] = canon["customer_id"].astype(str)
        if "churn" in canon.columns:
            y_c = canon["churn"].astype(int).to_numpy()
        else:
            print("  в каноне нет churn — пропущено")
            y_c = None
        if y_c is not None:
            canon_ap, canon_pos, canon_prev = evaluate(
                canon[feature_cols(canon)], y_c, args.folds)
            canon_exc = canon_ap - canon_prev
            print(f"{'канон':<12}{canon_pos:>10}{canon_prev:>11.4f}"
                  f"{canon_ap:>9.4f}{canon_exc:>9.4f}")
    else:
        print("  features_dedup.parquet нет")

    # --------------------------------------------------------- разбор
    print("\n" + "=" * 78)
    print("разбор")
    print("=" * 78)
    r = {row["rule"]: row for row in rows}
    d_ap = r["max"]["ap"] - r["min"]["ap"]
    d_prev = r["max"]["prevalence"] - r["min"]["prevalence"]
    d_exc = r["max"]["excess"] - r["min"]["excess"]

    print(f"max - min:")
    print(f"  AP:         {d_ap:+.4f}")
    print(f"  преваленс:  {d_prev:+.4f}")
    print(f"  excess:     {d_exc:+.4f}")
    print()
    share = abs(d_exc) / abs(d_ap) if d_ap else 0.0
    print(f"доля разницы AP, объяснённая excess: {share:.1%}")
    print(f"доля разницы AP, объяснённая преваленсом: {1 - share:.1%}")
    print()

    if abs(d_ap) < 0.005:
        print("разница по правилам мала — вопрос не в метке, а в шуме.")
    elif share < 0.35:
        print("РАЗНИЦА AP ПОЧТИ ЦЕЛИКОМ ОТ ПРЕВАЛЕНСА:")
        print("  правило max отбирает в выборку больше ушедших, AP растёт")
        print("  механически. Это НЕ улучшение ранжирования.")
        print("  В документ: правило min даёт выборку с долей 0.1830;")
        print("  смена правила меняет целевую переменную, а не модель.")
    elif share > 0.7:
        print("РАЗНИЦА AP ПОЧТИ ЦЕЛИКОМ ОТ КАЧЕСТВА РАНЖИРОВАНИЯ:")
        print("  преваленс почти не меняется, а excess растёт.")
        print("  Это уже вопрос к модели, а не к определению метки.")
    else:
        print("РАЗНИЦА СМЕШАННАЯ: часть от преваленса, часть от ранжирования.")
        print(f"  от преваленса {1 - share:.0%}, от ранжирования {share:.0%}.")
        print("  В документе надо назвать обе части отдельно.")

    # ---------------------------------------------------- стабильность
    print("\nстабильность по 20 розыгрышам:")
    for col, name in (("prevalence", "преваленс"), ("ap", "AP"),
                      ("excess", "excess")):
        vals = d[col].to_numpy()
        print(f"  {name:<10} среднее {vals.mean():.4f}  "
              f"std {vals.std(ddof=1):.4f}  "
              f"размах {vals.max() - vals.min():.4f}")
    ratio = d["excess"].std(ddof=1) / d["ap"].std(ddof=1)
    print(f"\n  std(excess) / std(AP) = {ratio:.2f}")
    if ratio < 0.75:
        print("  excess стабильнее AP → часть разброса AP вносит преваленс,")
        print("  а не модель. Это и надо назвать в оговорке.")
    else:
        print("  excess не стабильнее AP → разброс в основном от ранжирования.")

    # ------------------------------------------------------------- CSV
    out = pd.DataFrame(rows + draws)
    if not np.isnan(canon_ap):
        out.loc[len(out)] = {"rule": "canon", "positives": int(round(canon_prev * EXPECTED_PROFILES)),
                             "prevalence": round(canon_prev, 4),
                             "ap": round(canon_ap, 4),
                             "excess": round(canon_exc, 4)}
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nзаписано: {OUT_CSV.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
