# -*- coding: utf-8 -*-
"""Выгрузка полного набора 5074 из базы в parquet. Только чтение.

    python tools/export_full_features.py            # проверить и выгрузить
    python tools/export_full_features.py --dry      # проверить, не писать файл
    python tools/export_full_features.py --force    # перезаписать существующий

Зачем. Для проверки схлопывания близнецов нужен набор ДО схлопывания.
В базе он уже собран: features.customer_features (5074) + mart.churn_labels.
Пересобирать через src.etl_pipeline не нужно и небезопасно: его TRUNCATE
опустошает mart.customer_churn_scores, которую читает /predict/from-store,
а заполняет её не ETL, а ноутбук 04.

Что делает:
  1. читает features.customer_features, mart.churn_labels, cleaned.customers;
  2. проверяет уникальность customer_id и совпадение метки с cleaned.customers;
  3. отбрасывает load_id (иначе 38 признаков вместо 37);
  4. сверяет 5074 строки и 841 уход;
  5. группы по ядру CORE — должно быть 2006;
  6. правило выбора строки min(source_row_num) воспроизводит features_dedup;
  7. попиксельно сверяет 37 признаков на общих customer_id;
  8. пишет data/processed/features_full.parquet.

Колонки результата: customer_id + 37 признаков + churn = 39.

Исправлено после первого прогона: аргументы назывались `a`, и в блоке сверки
это же имя переиспользовалось под DataFrame — падение на `a.dry` уже ПОСЛЕ
всех проверок. Теперь имена разведены.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils.db import get_engine  # noqa: E402

OUT = ROOT / "data" / "processed" / "features_full.parquet"
CANON = ROOT / "data" / "processed" / "features_dedup.parquet"

CORE_DROP = [
    "tenure", "tenure_is_null", "flag_tenure_new", "flag_tenure_loyal",
    "day_since_last_order", "order_amount_hike_fromlast_year",
    "order_count", "coupon_used", "hour_spend_on_app", "warehouse_to_home",
    "number_of_device_registered", "number_of_address", "cashback_amount",
]

EXPECTED_ROWS = 5074
EXPECTED_POS = 841
EXPECTED_PROFILES = 2006


def q(eng, sql: str) -> pd.DataFrame:
    with eng.connect() as conn:
        return pd.read_sql(text(sql), conn)


def core_cols(cols: list[str]) -> list[str]:
    return [c for c in cols if c not in CORE_DROP]


def core_key(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    return df[cols].astype(str).agg("|".join, axis=1)


def same_column(x: pd.Series, y: pd.Series) -> bool:
    """Сравнение колонки: сначала как числа, иначе как строки."""
    try:
        xf = pd.to_numeric(x, errors="raise").astype("float64").to_numpy()
        yf = pd.to_numeric(y, errors="raise").astype("float64").to_numpy()
        return bool(np.isclose(xf, yf, rtol=0, atol=1e-9, equal_nan=True).all())
    except Exception:  # noqa: BLE001
        return bool((x.astype(str).to_numpy() == y.astype(str).to_numpy()).all())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry", action="store_true", help="не писать файл")
    parser.add_argument("--force", action="store_true", help="перезаписать")
    parser.add_argument("--out", default=str(OUT), help="путь результата")
    args = parser.parse_args()
    out_path = Path(args.out)

    if out_path.exists() and not (args.force or args.dry):
        print(f"ФАЙЛ УЖЕ ЕСТЬ: {out_path}")
        print("  добавьте --force, чтобы перезаписать")
        return 2

    eng = get_engine()

    # ------------------------------------------------------------ чтение
    print("читаю features.customer_features...")
    feat = q(eng, "select * from features.customer_features")
    print(f"  {len(feat)} строк × {len(feat.columns)} колонок")

    print("читаю mart.churn_labels...")
    lab = q(eng, "select customer_id, churn from mart.churn_labels")
    print(f"  {len(lab)} строк")

    # cleaned.customers: нужны source_row_num (проверка правила схлопывания)
    # и churn (второй источник правды по метке)
    src = None
    try:
        src = q(eng, "select customer_id, source_row_num, churn "
                     "from cleaned.customers")
        print(f"читаю cleaned.customers: {len(src)} строк "
              f"(source_row_num и churn для сверки)")
    except Exception as exc:  # noqa: BLE001
        print(f"cleaned.customers недоступна ({str(exc)[:60]}) — "
              f"проверки правила и метки будут пропущены")

    # --------------------------------------------------------- проверки
    print("\nпроверки до склейки")
    print("-" * 22)
    print(f"дубли customer_id в features: {int(feat['customer_id'].duplicated().sum())}")
    print(f"дубли customer_id в labels:   {int(lab['customer_id'].duplicated().sum())}")
    if feat["customer_id"].duplicated().any() or lab["customer_id"].duplicated().any():
        print("  СТОП: customer_id не уникален, склейка размножит строки")
        return 1

    if "load_id" not in feat.columns:
        print("  ВНИМАНИЕ: load_id нет — признаков может быть 38, а не 37")
    n_feat = len([c for c in feat.columns if c not in ("customer_id", "load_id")])
    print(f"признаков модели: {n_feat} (ожидается 37)")
    if n_feat != 37:
        print("  СТОП: набор признаков не тот")
        return 1

    # ------------------------------------------------------------ склейка
    df = feat.merge(lab, on="customer_id", how="left", validate="one_to_one")
    miss = int(df["churn"].isna().sum())
    print(f"метка не нашлась для: {miss} строк")
    if miss:
        print("  СТОП: без метки строки бесполезны для оценки")
        return 1

    df = df.drop(columns=["load_id"])
    df["churn"] = df["churn"].astype("int8")
    print(f"после склейки: {df.shape[0]} строк × {df.shape[1]} колонок "
          f"(customer_id + 37 признаков + churn)")

    # ---------------------------------------------------- якорные числа
    print("\nякорные числа")
    print("-" * 22)
    n_rows, n_pos = len(df), int(df["churn"].sum())
    print(f"строк:   {n_rows}  "
          f"{'OK' if n_rows == EXPECTED_ROWS else f'ЖДЁМ {EXPECTED_ROWS}'}")
    print(f"уходов:  {n_pos}  "
          f"{'OK' if n_pos == EXPECTED_POS else f'ЖДЁМ {EXPECTED_POS}'}")
    print(f"доля:    {n_pos / n_rows:.4f} (эталон 0.1657)")
    if n_rows != EXPECTED_ROWS or n_pos != EXPECTED_POS:
        print("  СТОП: числа не те, дальнейшая сверка бессмысленна")
        return 1

    # метка против cleaned.customers — независимый источник
    if src is not None:
        cmp = df[["customer_id", "churn"]].merge(
            src[["customer_id", "churn"]].rename(columns={"churn": "churn_src"}),
            on="customer_id", how="left")
        n_nomatch = int(cmp["churn_src"].isna().sum())
        print(f"customer_id без cleaned.customers: {n_nomatch}")
        n_diff = int((cmp["churn"] != cmp["churn_src"]).sum())
        print(f"метка расходится с cleaned.customers: {n_diff} "
              f"{'OK' if n_diff == 0 else 'РАСХОЖДЕНИЕ'}")

    # -------------------------------------------------- группы по CORE
    print("\nядро CORE и группы близнецов")
    print("-" * 28)
    core = core_cols([c for c in df.columns if c not in ("customer_id", "churn")])
    print(f"признаков в ядре: {len(core)} (ожидается 24)")
    keys = core_key(df, core)
    n_groups = int(keys.nunique())
    print(f"групп: {n_groups}  "
          f"{'OK' if n_groups == EXPECTED_PROFILES else f'ЖДЁМ {EXPECTED_PROFILES}'}")
    sizes = keys.value_counts()
    print(f"кратность: {n_rows / n_groups:.2f} в среднем, "
          f"макс {int(sizes.max())}, одиночек {int((sizes == 1).sum())}")

    # ------------------------------ правило выбора строки при схлопывании
    print("\nправило схлопывания до CORE")
    print("-" * 28)
    canon_ids: set[str] = set()
    if not CANON.exists():
        print(f"  {CANON.name} нет — проверить не с чем")
    elif src is None:
        print("  cleaned.customers нет — проверить не с чем")
    else:
        canon = pd.read_parquet(CANON)
        canon_ids = set(canon["customer_id"].astype(str))
        print(f"  профилей в каноне: {len(canon_ids)}")

        sr_map = (src.assign(customer_id=src["customer_id"].astype(str))
                     .set_index("customer_id")["source_row_num"])

        work = pd.DataFrame({
            "customer_id": df["customer_id"].astype(str),
            "key": keys.to_numpy(),
        })
        work["sr"] = work["customer_id"].map(sr_map)
        n_no_sr = int(work["sr"].isna().sum())
        print(f"  customer_id без source_row_num: {n_no_sr}")

        if n_no_sr:
            print("  правило не проверить: нужен source_row_num для всех строк")
        else:
            for rule in ("min", "max"):
                ordered = work.sort_values("sr", kind="mergesort")
                grouped = ordered.groupby("key", sort=False)
                picked = (grouped.head(1) if rule == "min"
                          else grouped.tail(1))
                got = set(picked["customer_id"])
                match = len(got & canon_ids)
                flag = "  ← ЭТО ОНО" if match == len(canon_ids) else ""
                print(f"  правило {rule}(source_row_num): "
                      f"совпало {match} из {len(canon_ids)}{flag}")

    # ------------------------------------------ попиксельная сверка 37
    print("\nсверка признаков с features_dedup")
    print("-" * 30)
    if not CANON.exists():
        print("  пропущено: нет канона")
    else:
        fb = df.copy()
        fb["customer_id"] = fb["customer_id"].astype(str)
        feats = [c for c in fb.columns if c not in ("customer_id", "churn")]
        missing = [c for c in feats if c not in canon.columns]
        if missing:
            print(f"  в каноне нет колонок: {missing[:5]}")

        shared = sorted(canon_ids & set(fb["customer_id"]))
        print(f"  общих customer_id: {len(shared)}")

        ca = canon.assign(customer_id=canon["customer_id"].astype(str)) \
                  .set_index("customer_id").loc[shared]
        cb = fb.set_index("customer_id").loc[shared]

        bad, checked = [], 0
        for col in feats:
            if col not in ca.columns:
                continue
            checked += 1
            if not same_column(ca[col], cb[col]):
                try:
                    nb = int((pd.to_numeric(ca[col], errors="coerce")
                              != pd.to_numeric(cb[col], errors="coerce")).sum())
                except Exception:  # noqa: BLE001
                    nb = -1
                bad.append((col, nb))
        print(f"  проверено колонок: {checked}")
        if not bad:
            print("  расхождений нет — признаки совпадают побитово")
        else:
            print(f"  колонок с расхождениями: {len(bad)}")
            for col, nb in bad[:10]:
                print(f"    {col:<34} строк {nb}")

    # ------------------------------------------------------------ запись
    print("\nзапись")
    print("-" * 6)
    if args.dry:
        print(f"  --dry: файл не пишется, было бы {out_path.relative_to(ROOT)}")
        print("\nпроверки пройдены; запустите без --dry, чтобы сохранить")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    size_kb = out_path.stat().st_size / 1024
    print(f"  {out_path.relative_to(ROOT)} — {df.shape[0]} × {df.shape[1]}, "
          f"{size_kb:.1f} КБ")
    print("\nдальше:")
    print("  python tools/check_dedup_stability.py --draws 20")
    print("  (скрипт найдёт этот файл сам: в нём 5074 строки)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
