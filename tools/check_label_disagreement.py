# -*- coding: utf-8 -*-
"""Прямая проверка гипотезы: разница правил идёт от расхождения меток.

    python tools/check_label_disagreement.py
    python tools/check_label_disagreement.py --folds 15

Что известно. Правило min(source_row_num) даёт AP 0.8591, max — 0.8874,
разница +0.0283 при почти одинаковом преваленсе (-0.0010). Проверка по
наборам признаков: на 24 полях ядра разница ОСТАЁТСЯ (+0.0213), на 13
отброшенных почти исчезает (+0.0023). Ядро у близнецов одинаково по
построению ключа — значит различие приходит не из признаков, а из МЕТКИ.

Гипотеза: в 152 группах метка расходится, и min/max берут противоположные
ответы. Тогда весь эффект правила — подмена целевой переменной.

Проверка:
  1. сколько позитивов даёт min и max внутри 152 «спорных» групп;
  2. сколько строк меняют метку между min и max;
  3. AP на выбранных представителях спорных групп — разница большая;
  4. AP на выбранных представителях согласованных групп — разницы НЕТ;
  5. контроль: AP на всех 2006 профилях, должно выйти 0.8591 / 0.8874.

Пункт 4 решающий: если на согласованных группах min и max совпадают,
механизм доказан — правило выбирает, какую метку взять, а не признаки.

Исправлено после первого прогона: сравнения шли ПО ПОЗИЦИИ в отсортированном
по индексу массиве, а не по группе. Отсюда ложные «4 из 2006» и «2002 из 2006»,
и падение на сравнении Series с разными метками индекса. Теперь всё
сопоставляется по ключу группы.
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

FULL = ROOT / "data" / "processed" / "features_full.parquet"
OUT_CSV = ROOT / "docs" / "label_disagreement.csv"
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


def pick_one(keys: pd.Series, rank: pd.Series, rule: str) -> np.ndarray:
    """Индексы выбранных строк: min или max по rank внутри группы."""
    values = rank.to_numpy(dtype="float64")
    tmp = pd.DataFrame({"g": keys.to_numpy(), "r": values})
    tmp = tmp.sort_values(["g", "r"], kind="mergesort")
    grouped = tmp.groupby("g", sort=False)
    chosen = grouped.head(1) if rule == "min" else grouped.tail(1)
    return np.sort(chosen.index.to_numpy())


def picks_frame(full: pd.DataFrame, keys: pd.Series, idx: np.ndarray,
                y_all: np.ndarray, name: str) -> pd.DataFrame:
    """Таблица выбранных представителей с ключом группы в индексе."""
    return pd.DataFrame({
        "g": keys.to_numpy()[idx],
        "cid": full["customer_id"].to_numpy()[idx],
        "y": y_all[idx],
        "row_pos": idx,
    }, index=keys.to_numpy()[idx]).sort_index().rename_axis(None)


def safe_ap(X: pd.DataFrame, y: np.ndarray, folds: int) -> float:
    """AP на подмножестве; NaN, если в подмножестве один класс."""
    if len(np.unique(y)) < 2:
        return float("nan")
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    k = max(2, min(folds, n_pos, n_neg))
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
    proba = cross_val_predict(HistGradientBoostingClassifier(random_state=0, **PARAMS),
                              X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    return float(average_precision_score(y, proba))


def main() -> int:
    parser = argparse.ArgumentParser()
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
    feats = feature_cols(full)
    core = [c for c in feats if c not in CORE_DROP]

    print(f"файл: {FULL.name}, {n_rows} строк")
    print(f"позитивов {int(y_all.sum())} из {n_rows} ({y_all.mean():.4f})")
    print(f"признаков: {len(feats)} (ядро {len(core)})")

    keys = core_key(full, core)
    n_groups = int(keys.nunique())
    print(f"групп по ядру: {n_groups}")

    rank = full["customer_id"].map(load_source_rows())
    if rank.isna().any():
        raise SystemExit(f"нет source_row_num для {int(rank.isna().sum())} строк")
    print(f"source_row_num: сопоставлено {n_rows} из {n_rows}")

    idx_min = pick_one(keys, rank, "min")
    idx_max = pick_one(keys, rank, "max")
    print(f"\nmin-выборка: {len(idx_min)} профилей, "
          f"позитивов {int(y_all[idx_min].sum())}")
    print(f"max-выборка: {len(idx_max)} профилей, "
          f"позитивов {int(y_all[idx_max].sum())}")

    # ------------------------ сравнение ПО КЛЮЧУ ГРУППЫ, не по позиции
    om = picks_frame(full, keys, idx_min, y_all, "min")
    ox = picks_frame(full, keys, idx_max, y_all, "max")
    assert len(om) == len(ox) == n_groups, "выборки разной длины"

    same_row = int((om["cid"].to_numpy() == ox["cid"].to_numpy()).sum())
    print(f"\nвыбрана одна и та же строка: {same_row} из {n_groups} групп")
    print(f"правило меняет выбор:        {n_groups - same_row} групп")

    # -------------------------------------------- группы со спорной меткой
    print("\n" + "=" * 76)
    print("группы, где метка расходится")
    print("=" * 76)
    per_group = pd.DataFrame({"g": keys.to_numpy(), "y": y_all})
    nun = per_group.groupby("g")["y"].nunique()
    gsize = per_group.groupby("g")["y"].size()
    disc_keys = set(nun[nun > 1].index)
    n_disc = len(disc_keys)
    n_disc_rows = int(gsize[gsize.index.isin(disc_keys)].sum())
    print(f"групп с расходящейся меткой: {n_disc}")
    print(f"строк в этих группах:        {n_disc_rows} "
          f"({n_disc_rows / n_rows:.4f} от всех)")
    print("  на подмножество попадает по одному представителю на группу,")
    print(f"  то есть {n_disc} строк, а не {n_disc_rows}")

    disc_idx = sorted(disc_keys)
    om_d = om.loc[disc_idx]
    ox_d = ox.loc[disc_idx]
    pos_min, pos_max = int(om_d["y"].sum()), int(ox_d["y"].sum())
    n_changed = int((om_d["y"].to_numpy() != ox_d["y"].to_numpy()).sum())

    print(f"\nв этих {n_disc} группах:")
    print(f"  позитивов при min:  {pos_min}")
    print(f"  позитивов при max:  {pos_max}")
    print(f"  разница:            {pos_max - pos_min:+d}")
    print(f"  строк меняют метку: {n_changed} из {n_disc} групп "
          f"({n_changed / max(n_disc, 1):.4f})")
    if n_changed == 0:
        print("  метка ни разу не поменялась — гипотеза не подтверждается")

    # ---------------------------------------------- AP на подмножествах
    print("\n" + "=" * 76)
    print("AP на выбранных представителях: где именно разница")
    print("=" * 76)
    subsets = [
        ("спорные группы", om["g"].isin(disc_keys).to_numpy()),
        ("согласованные", ~om["g"].isin(disc_keys).to_numpy()),
        ("все группы", np.ones(n_groups, dtype=bool)),
    ]
    results = []
    print(f"{'подмножество':<20}{'строк':>7}{'позит.':>8}"
          f"{'min':>9}{'max':>9}{'max-min':>10}")
    for label, mask in subsets:
        pos_m = om.loc[mask, "row_pos"].to_numpy()
        pos_x = ox.loc[mask, "row_pos"].to_numpy()
        if len(pos_m) == 0:
            print(f"{label:<20}{0:>7}  нет строк")
            continue
        ap_min = safe_ap(full.loc[pos_m, feats], y_all[pos_m], args.folds)
        ap_max = safe_ap(full.loc[pos_x, feats], y_all[pos_x], args.folds)
        pos = int(y_all[pos_m].sum())
        print(f"{label:<20}{len(pos_m):>7}{pos:>8}"
              f"{ap_min:>9.4f}{ap_max:>9.4f}{ap_max - ap_min:>+10.4f}")
        results.append({"subset": label, "rows": len(pos_m), "positives": pos,
                        "ap_min": round(ap_min, 4), "ap_max": round(ap_max, 4),
                        "delta": round(ap_max - ap_min, 4)})

    # ------------------------------------------------------------- разбор
    print("\n" + "=" * 76)
    print("разбор")
    print("=" * 76)
    d_disc = next((r["delta"] for r in results if r["subset"] == "спорные группы"),
                  float("nan"))
    d_agree = next((r["delta"] for r in results if r["subset"] == "согласованные"),
                   float("nan"))
    d_all = next((r["delta"] for r in results if r["subset"] == "все группы"),
                 float("nan"))
    r_all = next((r for r in results if r["subset"] == "все группы"), None)

    print(f"на спорных группах:     {d_disc:+.4f}")
    print(f"на согласованных:       {d_agree:+.4f}")
    print(f"на всех (контроль):     {d_all:+.4f}")

    # контроль: все строки должны воспроизвести прежние числа
    if r_all is not None:
        ok_min = abs(r_all["ap_min"] - 0.8591) < 0.01
        ok_max = abs(r_all["ap_max"] - 0.8874) < 0.01
        print(f"  сверка с прошлым прогоном (0.8591 / 0.8874): "
              f"{'совпало' if ok_min and ok_max else 'РАСХОДИТСЯ'}")

    print()
    if not np.isnan(d_agree) and abs(d_agree) < 0.01 and abs(d_disc) > 0.02:
        print("МЕХАНИЗМ ДОКАЗАН: где метки согласованы, правило не влияет;")
        print(f"весь эффект сидит в {n_disc} группах с расходящейся меткой.")
        print()
        print("что писать в документ:")
        print(f"  0.8582 получено правилом min(source_row_num). В {n_disc} группах")
        print(f"  ({n_disc_rows} строк, {n_disc_rows / n_rows:.1%} набора) метка разная;")
        print(f"  другое правило дало бы до {abs(pos_max - pos_min)} позитивов разницы")
        print(f"  и AP до {abs(d_disc):.4f} иначе. Заявленный ДИ (±0.0141) этого")
        print("  не учитывает — полная неопределённость шире.")
    elif not np.isnan(d_agree):
        print("на согласованных группах разница тоже есть — дело не только в метке.")
        print("Смотреть сдвиг счётчиков в docs/core_shift.csv.")
    print()
    print("для сравнения:")
    print("  ядро 24:        max - min = +0.0213")
    print("  отброшенные 13: max - min = +0.0023")
    print("  все 37:         max - min = +0.0283")

    out = pd.DataFrame(results)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nзаписано: {OUT_CSV.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
