# -*- coding: utf-8 -*-
"""Шум от порядка строк: порог, ниже которого сравнения бессмысленны.

    python tools/check_order_noise.py             # 20 перестановок
    python tools/check_order_noise.py --draws 40
    python tools/check_order_noise.py --folds 15

Почему это нужно. Два прогона одного и того же сравнения (min против max)
дали разный max: 0.8874 и 0.8968. Причина не в данных, а в порядке строк:
StratifiedKFold режет по позиции в массиве, поэтому другой порядок — другие
фолды — другая AP. Пока эта величина не измерена, любые дельты сравнивать
не с чем.

Что мерит:
  1. AP в исходном порядке строк — воспроизводит прошлые числа;
  2. AP после сортировки по customer_id — детерминированная база, повторяема;
  3. N случайных перестановок одной и той же выборки → std и размах.

Дальше сравнивает с этим порогом известные дельты:
  +0.1443  спорные группы (152 строки)
  +0.0257  согласованные группы (1854 строки)
  +0.0283  все 37 признаков
  +0.0017  разница контроля (0.8968 против 0.8874) — шум того же рода

Если дельта меньше размаха по перестановкам, вывод о ней делать нельзя.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FULL = ROOT / "data" / "processed" / "features_full.parquet"
OUT_CSV = ROOT / "docs" / "order_noise.csv"

CORE_DROP = [
    "tenure", "tenure_is_null", "flag_tenure_new", "flag_tenure_loyal",
    "day_since_last_order", "order_amount_hike_fromlast_year",
    "order_count", "coupon_used", "hour_spend_on_app", "warehouse_to_home",
    "number_of_device_registered", "number_of_address", "cashback_amount",
]

NOT_FEATURES = {"customer_id", "churn", "churn_proba", "source_row_num"}

# дельты, которые надо оценить на фоне шума
KNOWN_DELTAS = [
    ("спорные группы", 0.1443),
    ("согласованные группы", 0.0257),
    ("все 37 признаков", 0.0283),
    ("ядро 24", 0.0213),
    ("отброшенные 13", 0.0023),
    ("контроль 0.8968 vs 0.8874", 0.0017),
]


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NOT_FEATURES]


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


def pick_one(keys: pd.Series, rank: pd.Series, rule: str) -> np.ndarray:
    values = rank.to_numpy(dtype="float64")
    tmp = pd.DataFrame({"g": keys.to_numpy(), "r": values})
    tmp = tmp.sort_values(["g", "r"], kind="mergesort")
    grouped = tmp.groupby("g", sort=False)
    chosen = grouped.head(1) if rule == "min" else grouped.tail(1)
    return np.sort(chosen.index.to_numpy())


def ap(X: pd.DataFrame, y: np.ndarray, folds: int) -> float:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    proba = cross_val_predict(HistGradientBoostingClassifier(random_state=0),
                              X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    return float(average_precision_score(y, proba))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=20, help="перестановок")
    parser.add_argument("--folds", type=int, default=15, help="фолдов")
    args = parser.parse_args()

    if not FULL.exists():
        raise SystemExit(f"НЕТ ФАЙЛА: {FULL}\n"
                         f"  сначала: python tools/export_full_features.py")

    full = pd.read_parquet(FULL)
    full["customer_id"] = full["customer_id"].astype(str)
    y_all = full["churn"].astype(int).to_numpy()
    feats = feature_cols(full)
    core = [c for c in feats if c not in CORE_DROP]

    print(f"файл: {FULL.name}, {len(full)} строк")
    print(f"позитивов {int(y_all.sum())} ({y_all.mean():.4f}), "
          f"признаков {len(feats)}")

    keys = core_key(full, core)
    n_groups = int(keys.nunique())
    rank = full["customer_id"].map(load_source_rows())
    if rank.isna().any():
        raise SystemExit("нет source_row_num для части строк")
    print(f"групп по ядру: {n_groups}")

    idx_min = pick_one(keys, rank, "min")
    idx_max = pick_one(keys, rank, "max")

    rng = np.random.default_rng(2026)
    all_rows = []

    print("\n" + "=" * 78)
    print("шум от порядка строк: одна и та же выборка, разный порядок")
    print("=" * 78)
    print(f"{'правило':<8}{'порядок':<26}{'AP':>9}")
    stats = {}
    for name, idx in (("min", idx_min), ("max", idx_max)):
        sub = full.loc[idx]
        y = y_all[idx]

        # 1. исходный порядок, как в файле
        ap_file = ap(sub[feats], y, args.folds)
        print(f"{name:<8}{'как в файле':<26}{ap_file:>9.4f}")

        # 2. сортировка по customer_id — детерминированная база
        order = np.argsort(sub["customer_id"].to_numpy())
        ap_sorted = ap(sub.iloc[order][feats], y[order], args.folds)
        print(f"{'':<8}{'по customer_id (база)':<26}{ap_sorted:>9.4f}")

        # 3. случайные перестановки
        vals = []
        for _ in range(args.draws):
            perm = rng.permutation(len(sub))
            vals.append(ap(sub.iloc[perm][feats], y[perm], args.folds))
        vals = np.array(vals)
        print(f"{'':<8}{f'{args.draws} перестановок, среднее':<26}"
              f"{vals.mean():>9.4f}")
        print(f"{'':<8}{'  std':<26}{vals.std(ddof=1):>9.4f}")
        print(f"{'':<8}{'  размах':<26}{vals.max() - vals.min():>9.4f}")
        print(f"{'':<8}{'  мин / макс':<26}"
              f"{vals.min():>9.4f} / {vals.max():.4f}")
        print()
        stats[name] = {"file": ap_file, "sorted": ap_sorted,
                       "draws": vals, "std": float(vals.std(ddof=1)),
                       "range": float(vals.max() - vals.min())}

        for i, v in enumerate(vals):
            all_rows.append({"rule": name, "kind": f"perm{i + 1:02d}", "ap": round(v, 4)})
        all_rows.append({"rule": name, "kind": "as_in_file", "ap": round(ap_file, 4)})
        all_rows.append({"rule": name, "kind": "sorted_by_id", "ap": round(ap_sorted, 4)})

    # ---------------------------------------------------------- сводка
    print("=" * 78)
    print("сводка по шуму")
    print("=" * 78)
    sd_min, sd_max = stats["min"]["std"], stats["max"]["std"]
    rg_min, rg_max = stats["min"]["range"], stats["max"]["range"]
    sd_pool = float(np.sqrt((sd_min ** 2 + sd_max ** 2) / 2))
    rg_pool = max(rg_min, rg_max)
    print(f"std:    min {sd_min:.4f}, max {sd_max:.4f}, "
          f"объединённый {sd_pool:.4f}")
    print(f"размах: min {rg_min:.4f}, max {rg_max:.4f}, "
          f"объединённый {rg_pool:.4f}")

    # дельта между правилами в детерминированном порядке
    d_sorted = stats["max"]["sorted"] - stats["min"]["sorted"]
    print(f"\nmax - min в детерминированном порядке (по customer_id): "
          f"{d_sorted:+.4f}")

    # ------------------------------------- что выше шума, а что нет
    print("\n" + "=" * 78)
    print("какие дельты переживают шум от порядка")
    print("=" * 78)
    print(f"{'дельта':<30}{'значение':>10}{'порог':>10}{'вердикт':>24}")
    thr = rg_pool
    for label, delta in KNOWN_DELTAS:
        verdict = ("выше шума" if delta > thr
                   else "в пределах шума" if delta > thr / 2
                   else "тонет в шуме")
        print(f"{label:<30}{delta:>+10.4f}{thr:>10.4f}{verdict:>24}")

    print("\n" + "=" * 78)
    print("разбор")
    print("=" * 78)
    print(f"порог (объединённый размах по перестановкам): {thr:.4f}")
    print(f"порог (2 стандартных отклонения, ~95%):      {2 * sd_pool:.4f}")
    print()
    if thr > 0.02:
        print("ПОРЯДОК СТРОК ВНОСИТ БОЛЬШУЮ НЕОПРЕДЕЛЁННОСТЬ:")
        print(f"  перестановка строк меняет AP до {thr:.4f}.")
        print("  Значит любая дельта меньше этого порога — не результат,")
        print("  а следствие того, как легли строки.")
        print()
        print("  что это меняет в выводах:")
        print("  · +0.0023 (отброшенные 13) — тонет в шуме, вывод снять;")
        print("  · +0.0283 (все 37) — на границе, требует фиксированного порядка;")
        print(f"  · +0.1443 (спорные группы) — "
              f"{'выше шума, вывод держится' if 0.1443 > thr else 'тоже тонет'}")
    else:
        print("порядок строк влияет умеренно, дельты выше ~0.02 можно обсуждать.")

    print()
    print("как исправить навсегда:")
    print("  перед любой оценкой сортировать по customer_id — тогда фолды")
    print("  детерминированы, и повторный прогон даёт то же число.")
    print(f"  В этой проверке такой порядок даёт max - min = {d_sorted:+.4f}.")

    out = pd.DataFrame(all_rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nзаписано: {OUT_CSV.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
