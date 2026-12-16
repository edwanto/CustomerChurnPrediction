# -*- coding: utf-8 -*-
"""Решающий тест механизма: откуда разница min против max.

    python tools/check_core_only_ap.py             # 10 розыгрышей
    python tools/check_core_only_ap.py --draws 20
    python tools/check_core_only_ap.py --folds 15

Гипотеза. Разница max - min = +0.0283 по AP, при том что преваленс почти
не менялся (-0.0010). Значит дело не в доле ухода, а в 13 признаках, которые
НЕ входят в ключ группировки, но входят в признаки модели:
tenure, day_since_last_order, order_count, coupon_used, cashback_amount и др.
Внутри группы близнецов эти 13 полей различаются (сдвинуты на +1), а 24 поля
ядра одинаковы по определению ключа.

Проверка в лоб, три набора признаков:

  1. только 24 ядра CORE — близнецы неразличимы, разница min/max должна
     схлопнуться почти до нуля (останется только эффект разных меток);
  2. только 13 отброшенных — разница должна остаться или вырасти;
  3. все 37 — контроль, ожидается около +0.0283.

Если разница есть ở 2 и нет ở 1 — механизм доказан: правило схлопывания
меняет не метку, а какие значения шумовых счётчиков попадают в датасет.

Побочно печатается прямое доказательство сдвига: средние значения 13 полей
в min-выборке и max-выборке и число групп, где они различаются.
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
OUT_CSV = ROOT / "docs" / "core_only_ap.csv"
PARAMS_JSON = ROOT / "docs" / "model_params_hgb.json"
PARAMS = json.loads(PARAMS_JSON.read_text(encoding="utf-8")) if PARAMS_JSON.exists() else {}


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


def pick_one(keys: pd.Series, rank: pd.Series, rule: str,
             rng: np.random.Generator | None = None) -> np.ndarray:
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


def oof_ap(X: pd.DataFrame, y: np.ndarray, folds: int) -> float:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    proba = cross_val_predict(HistGradientBoostingClassifier(random_state=0, **PARAMS),
                              X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    return float(average_precision_score(y, proba))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=10, help="розыгрышей")
    parser.add_argument("--folds", type=int, default=15, help="фолдов")
    args = parser.parse_args()

    if not FULL.exists():
        raise SystemExit(f"НЕТ ФАЙЛА: {FULL}\n"
                         f"  сначала: python tools/export_full_features.py")

    full = pd.read_parquet(FULL)
    full["customer_id"] = full["customer_id"].astype(str)
    if "churn" not in full.columns:
        raise SystemExit("в файле нет колонки churn")

    n_rows = len(full)
    y_all = full["churn"].astype(int).to_numpy()
    print(f"файл: {FULL.name}, {n_rows} строк")
    print(f"позитивов {int(y_all.sum())} из {n_rows} ({y_all.mean():.4f})")

    all_feats = feature_cols(full)
    core = [c for c in all_feats if c not in CORE_DROP]
    other = [c for c in all_feats if c in CORE_DROP]
    print(f"\nвсего признаков: {len(all_feats)}")
    print(f"ядро CORE:          {len(core)}")
    print(f"отброшенных:        {len(other)}")
    if len(core) + len(other) != len(all_feats):
        raise SystemExit("разбиение признаков не сходится")
    if len(other) != 13:
        print(f"  ВНИМАНИЕ: отброшенных {len(other)}, ожидалось 13")

    keys = core_key(full, core)
    n_groups = int(keys.nunique())
    print(f"\nгрупп по ядру: {n_groups}")

    rank = full["customer_id"].map(load_source_rows())
    if rank.isna().any():
        raise SystemExit(f"нет source_row_num для {int(rank.isna().sum())} строк")
    print(f"source_row_num: сопоставлено {n_rows} из {n_rows}")

    idx_min = pick_one(keys, rank, "min")
    idx_max = pick_one(keys, rank, "max")

    # ------------------------------------------- проверка: ядро совпадает
    print("\n" + "=" * 74)
    print("проверка: у min- и max-выборки ядро CORE должно совпадать")
    print("=" * 74)
    k_min = core_key(full.loc[idx_min], core).to_numpy()
    k_max = core_key(full.loc[idx_max], core).to_numpy()
    same_key = int((k_min == k_max).sum())
    print(f"совпало групп по всем {len(core)} полям ядра: "
          f"{same_key} из {n_groups}")
    if same_key != n_groups:
        print("  ВНИМАНИЕ: ядро различается — ключ собран не по этим полям!")

    # ------------------------------------ сдвиг 13 полей между выборками
    print("\n" + "=" * 74)
    print("сдвиг 13 отброшенных полей: min-выборка против max-выборки")
    print("=" * 74)
    print(f"{'поле':<38}{'среднее min':>12}{'среднее max':>12}{'Δ':>9}")

    shift_rows = []
    for col in other:
        a = pd.to_numeric(full.loc[idx_min, col], errors="coerce")
        b = pd.to_numeric(full.loc[idx_max, col], errors="coerce")
        ma, mb = float(a.mean()), float(b.mean())
        n_diff = int((a.to_numpy() != b.to_numpy()).sum())
        print(f"  {col:<36}{ma:>12.3f}{mb:>12.3f}{mb - ma:>+9.3f}"
              f"   различается в {n_diff} группах")
        shift_rows.append({"field": col, "mean_min": round(ma, 4),
                           "mean_max": round(mb, 4),
                           "delta": round(mb - ma, 4), "n_groups_diff": n_diff})

    # ------------------------------------------------ три набора признаков
    print("\n" + "=" * 74)
    print("AP: три набора признаков × правила min/max")
    print("=" * 74)

    sets = [("ядро 24", core), ("отброшенные 13", other), ("все 37", all_feats)]
    results = []
    print(f"{'набор':<18}{'min':>9}{'max':>9}{'max-min':>10}")
    for label, cols in sets:
        ap_min = oof_ap(full.loc[idx_min, cols], y_all[idx_min], args.folds)
        ap_max = oof_ap(full.loc[idx_max, cols], y_all[idx_max], args.folds)
        results.append({"set": label, "n_features": len(cols),
                        "ap_min": round(ap_min, 4), "ap_max": round(ap_max, 4),
                        "delta": round(ap_max - ap_min, 4)})
        print(f"{label:<18}{ap_min:>9.4f}{ap_max:>9.4f}{ap_max - ap_min:>+10.4f}")

    # --------------------------------------------- розыгрыши по наборам
    print("\n" + "=" * 74)
    print(f"розыгрыши: {args.draws} на каждый набор (для масштаба шума)")
    print("=" * 74)
    rng = np.random.default_rng(2026)
    draw_ids = [pick_one(keys, rank, "random", rng) for _ in range(args.draws)]

    draw_stats = {}
    for label, cols in sets:
        vals = [oof_ap(full.loc[ix, cols], y_all[ix], args.folds)
                for ix in draw_ids]
        arr = np.array(vals)
        draw_stats[label] = arr
        print(f"{label:<18} среднее {arr.mean():.4f}  std {arr.std(ddof=1):.4f}  "
              f"размах {arr.max() - arr.min():.4f}")

    # --------------------------------------------------------- разбор
    print("\n" + "=" * 74)
    print("разбор")
    print("=" * 74)
    d_core = results[0]["delta"]
    d_other = results[1]["delta"]
    d_all = results[2]["delta"]

    print(f"разница max - min:")
    print(f"  только ядро 24:      {d_core:+.4f}")
    print(f"  только отброшенные:  {d_other:+.4f}")
    print(f"  все 37:              {d_all:+.4f}")
    print()
    if abs(d_core) < 0.01 and abs(d_other) >= 0.01:
        print("МЕХАНИЗМ ДОКАЗАН: на ядре разница исчезает, на отброшенных остаётся.")
        print("Правило схлопывания меняет не метку, а значения 13 шумовых полей,")
        print("попадающих в датасет. Модель их использует, поэтому AP зависит от")
        print("выбора строки внутри группы.")
    elif abs(d_core) >= 0.01:
        print("НА ЯДРЕ РАЗНИЦА ОСТАЛАСЬ — значит дело не только в 13 полях.")
        print("Причина в метках: в 152 группах они расходятся, и min/max берут")
        print("противоположные ответы. Смотреть таблицу сдвига выше.")
    else:
        print("разница мала на всех наборах — вывод неопределённый.")

    print()
    print("что это значит для 0.8582:")
    print("  правило min(source_row_num) — одна из точек континуума, не лучше")
    print("  и не хуже random: по 20 розыгрышам канон стоял на 45-м процентиле.")
    print("  но размах по правилам (0.0456) шире заявленного ДИ (±0.0141),")
    print("  поэтому интервал в quality.json не учитывает эту неопределённость.")

    out = pd.DataFrame(results)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    sh = ROOT / "docs" / "core_shift.csv"
    pd.DataFrame(shift_rows).to_csv(sh, index=False, encoding="utf-8-sig")
    print(f"\nзаписано: {OUT_CSV.relative_to(ROOT)}")
    print(f"          {sh.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
