# -*- coding: utf-8 -*-
"""Парное сравнение min и max на общих перестановках.

    python tools/check_paired_rule.py              # 20 перестановок
    python tools/check_paired_rule.py --draws 50
    python tools/check_paired_rule.py --folds 15

Зачем. Шум от порядка строк измерен: std 0.0068, размах 0.0279. Он того же
порядка, что дельты между правилами (+0.0283, +0.0380), поэтому сравнивать
min и max как два независимых числа нельзя — разница тонет в том, как легли
строки.

Идея парности. Обе выборки (min и max) упорядочиваются одинаково — сначала
по customer_id, затем к обеим применяется ОДНА И ТА ЖЕ перестановка позиций.
Тогда фолды в обеих моделях нарезаны по одной схеме, и разница по каждой
перестановке считается при одинаковых условиях. Шум разбиения в разнице
сокращается — как при парном тесте.

Важная оговорка, которую нельзя прятать: строки в выборках РАЗНЫЕ
(разные customer_id), поэтому парность неполная. Она убирает шум порядка,
но не шум выборки. Остаточная систематическая разница и есть эффект правила.

Отдельно мерится подмножество 152 спорных групп — у него СВОЙ порог шума,
порог на 2006 строках к нему неприменим: 62 позитива на 152 строках дают
разброс в разы больше.

Итог: печатается средняя разница, её std, интервал по перестановкам,
знаковый тест и вердикт — переживает ли разница собственный шум.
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
OUT_CSV = ROOT / "docs" / "paired_rule.csv"

CORE_DROP = [
    "tenure", "tenure_is_null", "flag_tenure_new", "flag_tenure_loyal",
    "day_since_last_order", "order_amount_hike_fromlast_year",
    "order_count", "coupon_used", "hour_spend_on_app", "warehouse_to_home",
    "number_of_device_registered", "number_of_address", "cashback_amount",
]

NOT_FEATURES = {"customer_id", "churn", "churn_proba", "source_row_num"}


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
    """AP на внефолдовых баллах; число фолдов ограничено меньшим классом."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    if len(np.unique(y)) < 2:
        return float("nan")
    k = max(2, min(folds, int(y.sum()), len(y) - int(y.sum())))
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
    proba = cross_val_predict(HistGradientBoostingClassifier(random_state=0),
                              X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    return float(average_precision_score(y, proba))


def paired_block(label: str, idx_a: np.ndarray, idx_b: np.ndarray,
                 full: pd.DataFrame, y_all: np.ndarray, feats: list[str],
                 folds: int, draws: int, rng: np.random.Generator) -> dict:
    """Парное сравнение: одна перестановка применяется к обеим выборкам.

    idx_a — правило min, idx_b — правило max (или наоборот: order matters
    только для знака). Обе выборки предварительно сортируются по customer_id,
    чтобы стартовое состояние у них было одинаковым.
    """
    sub_a = full.loc[idx_a].sort_values("customer_id").reset_index(drop=True)
    sub_b = full.loc[idx_b].sort_values("customer_id").reset_index(drop=True)
    ya = sub_a["churn"].astype(int).to_numpy()
    yb = sub_b["churn"].astype(int).to_numpy()
    Xa, Xb = sub_a[feats], sub_b[feats]

    print(f"\n{label}: {len(sub_a)} против {len(sub_b)} строк, "
          f"позитивов {int(ya.sum())} против {int(yb.sum())}")

    base_a = ap(Xa, ya, folds)
    base_b = ap(Xb, yb, folds)
    print(f"  без перестановки (по customer_id): {base_a:.4f} / {base_b:.4f}, "
          f"Δ {base_b - base_a:+.4f}")

    deltas, va, vb = [], [], []
    for _ in range(draws):
        n = len(sub_a)
        perm = rng.permutation(n)
        a = ap(Xa.iloc[perm], ya[perm], folds)
        # та же перестановка индексов; если длины разные — по короткой
        perm_b = perm if len(sub_b) == n else rng.permutation(len(sub_b))
        b = ap(Xb.iloc[perm_b], yb[perm_b], folds)
        if np.isnan(a) or np.isnan(b):
            continue
        va.append(a)
        vb.append(b)
        deltas.append(b - a)

    va, vb, deltas = np.array(va), np.array(vb), np.array(deltas)
    if len(deltas) == 0:
        print("  все перестановки отброшены: в подмножестве один класс")
        return {"label": label, "n": len(sub_a), "pos": int(ya.sum()),
                "delta": float("nan"), "std": float("nan"),
                "lo": float("nan"), "hi": float("nan"),
                "wins": 0, "draws": 0}

    d_mean = float(deltas.mean())
    d_std = float(deltas.std(ddof=1)) if len(deltas) > 1 else float("nan")
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    wins = int((deltas > 0).sum())

    print(f"  разница по {len(deltas)} перестановкам: "
          f"среднее {d_mean:+.4f}, std {d_std:.4f}")
    print(f"  интервал по перестановкам: [{lo:+.4f}; {hi:+.4f}]")
    print(f"  разница > 0 в {wins} из {len(deltas)} перестановок")
    print(f"  std самих AP: {va.std(ddof=1):.4f} / {vb.std(ddof=1):.4f}"
          f" → парность сократила шум "
          f"в {va.std(ddof=1) / max(d_std, 1e-9):.1f} раза")

    verdict = ("интервал не накрывает 0 — разница устойчива"
               if lo > 0 else
               "интервал накрывает 0 — разница не доказана")
    print(f"  вердикт: {verdict}")

    return {"label": label, "n": len(sub_a), "pos": int(ya.sum()),
            "delta": round(d_mean, 4), "std": round(d_std, 4),
            "lo": round(float(lo), 4), "hi": round(float(hi), 4),
            "wins": wins, "draws": len(deltas)}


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

    # какие группы спорные
    per_group = pd.DataFrame({"g": keys.to_numpy(), "y": y_all})
    nun = per_group.groupby("g")["y"].nunique()
    disc_keys = set(nun[nun > 1].index)
    print(f"групп с расходящейся меткой: {len(disc_keys)}")

    group_of = pd.Series(keys.to_numpy(), index=full.index)
    mask_min = group_of.loc[idx_min].isin(disc_keys).to_numpy()
    mask_max = group_of.loc[idx_max].isin(disc_keys).to_numpy()

    rng = np.random.default_rng(2026)
    rows = []

    print("\n" + "=" * 80)
    print("парное сравнение: max против min на общих перестановках")
    print("=" * 80)

    rows.append(paired_block("все 2006 профилей", idx_min, idx_max, full,
                             y_all, feats, args.folds, args.draws, rng))
    rows.append(paired_block("152 спорных групп", idx_min[mask_min],
                             idx_max[mask_max], full, y_all, feats,
                             args.folds, args.draws, rng))
    rows.append(paired_block("1854 согласованных", idx_min[~mask_min],
                             idx_max[~mask_max], full, y_all, feats,
                             args.folds, args.draws, rng))

    # ------------------------------------------------------------ итог
    print("\n" + "=" * 80)
    print("итог")
    print("=" * 80)
    print(f"{'выборка':<24}{'строк':>7}{'позит.':>8}{'Δ':>9}{'std':>8}"
          f"{'интервал':>22}{'выше 0':>10}")
    for r in rows:
        ci = f"[{r['lo']:+.4f}; {r['hi']:+.4f}]" if not np.isnan(r["lo"]) else "—"
        wins = f"{r['wins']}/{r['draws']}" if r["draws"] else "—"
        print(f"{r['label']:<24}{r['n']:>7}{r['pos']:>8}"
              f"{r['delta']:>+9.4f}{r['std']:>8.4f}{ci:>22}{wins:>10}")

    print()
    for r in rows:
        if np.isnan(r["delta"]):
            continue
        ok = r["lo"] > 0
        print(f"  {r['label']}: {r['delta']:+.4f} "
              f"{'— выдерживает парный контроль' if ok else '— не выдерживает'}")

    print()
    print("чего этот тест НЕ доказывает:")
    print("  парность убирает шум порядка строк, но не шум выборки:")
    print("  строки в двух выборках РАЗНЫЕ (разные customer_id), поэтому")
    print("  остаточная разница остаётся систематической, а не случайной.")
    print("  Вывод годится в одну сторону: если разница НЕ переживает общий")
    print("  порядок, то её не было вовсе.")
    print()
    print("напоминание из прошлых прогонов:")
    print("  шум порядка строк: std 0.0068, размах 0.0279")
    print("  шум CV-seed:       std 0.0060")
    print("  полная методическая неопределённость ≈ 0.0091")
    print("  заявленный ДИ в quality.json: ±0.0141 (только шум выборки)")
    print("  полная: sqrt(0.0141^2 + 0.0091^2) ≈ 0.017")

    out = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nзаписано: {OUT_CSV.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
