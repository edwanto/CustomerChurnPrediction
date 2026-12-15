# -*- coding: utf-8 -*-
"""Разбор групп ядра: дубли с шумом или разные клиенты?

    python tools/inspect_group.py                 # состав ядра + 6 групп
    python tools/inspect_group.py --groups 12
    python tools/inspect_group.py --only 7        # одна группа по номеру
    python tools/inspect_group.py --size 27       # только группы такого размера

Зачем. По 24 полям ядра клиенты неразличимы, а метка в 152 группах расходится.
Два прочтения:

  · это дубли одной записи, счётчики у которых сдвинуты на +1 — тогда
    схлопывание оправдано, а метка копии произвольна;
  · это разные люди, случайно совпавшие по категориальному профилю — тогда
    схлопывание выбросило 1245 реальных строк.

Проверка — не статистика, а чтение данных. Скрипт печатает:

  1. из каких полей состоит ядро и сколько у них значений (насколько груб ключ);
  2. размеры групп;
  3. ключевой тест: идут ли счётчики внутри группы как +1, +2, +3 при порядке
     по source_row_num. Ровная последовательность = дубль с шумом.
     Служебный разброс = разные люди;
  4. таблицы конкретных групп: 13 полей вне ядра и метка.

Ничего не меняет, только читает.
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
OUT_CSV = ROOT / "docs" / "group_inspection.csv"

CORE_DROP = [
    "tenure", "tenure_is_null", "flag_tenure_new", "flag_tenure_loyal",
    "day_since_last_order", "order_amount_hike_fromlast_year",
    "order_count", "coupon_used", "hour_spend_on_app", "warehouse_to_home",
    "number_of_device_registered", "number_of_address", "cashback_amount",
]

NOT_FEATURES = {"customer_id", "churn", "churn_proba", "source_row_num"}

# счётчики, по которым проверяется «+1 на каждом шаге»
COUNTERS = ["order_count", "coupon_used", "number_of_address",
            "number_of_device_registered", "hour_spend_on_app",
            "warehouse_to_home"]


def load_source_rows() -> pd.Series | None:
    try:
        from sqlalchemy import text
        from src.utils.db import get_engine
        eng = get_engine()
        with eng.connect() as conn:
            df = pd.read_sql(
                text("select customer_id, source_row_num from cleaned.customers"),
                conn)
        df["customer_id"] = df["customer_id"].astype(str)
        return df.set_index("customer_id")["source_row_num"]
    except Exception as exc:  # noqa: BLE001
        print(f"source_row_num недоступен ({str(exc)[:60]}) — беру порядок в файле")
        return None


def title(text: str) -> None:
    print("\n" + text)
    print("=" * len(text))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", type=int, default=6, help="сколько групп показать")
    parser.add_argument("--only", type=int, default=None, help="номер группы")
    parser.add_argument("--size", type=int, default=None, help="фильтр по размеру")
    parser.add_argument("--rows", type=int, default=8, help="строк на группу")
    args = parser.parse_args()

    if not FULL.exists():
        raise SystemExit(f"НЕТ ФАЙЛА: {FULL}\n"
                         f"  сначала: python tools/export_full_features.py")

    full = pd.read_parquet(FULL)
    full["customer_id"] = full["customer_id"].astype(str)
    y = full["churn"].astype(int).to_numpy()
    feats = [c for c in full.columns if c not in NOT_FEATURES]
    core = [c for c in feats if c not in CORE_DROP]
    outside = [c for c in feats if c in CORE_DROP]

    print(f"файл: {FULL.name}, {len(full)} строк, "
          f"признаков {len(feats)} (ядро {len(core)}, вне ядра {len(outside)})")

    # ------------------------------------------- 1. из чего состоит ядро
    title("1. состав ядра: насколько груб ключ")
    print(f"{'поле':<36}{'значений':>10}   примеры")
    card_rows = []
    for c in core:
        vals = full[c].dropna()
        n_uniq = int(vals.nunique())
        sample = sorted(pd.unique(vals))[:4]
        shown = ", ".join(str(v) for v in sample)
        print(f"  {c:<34}{n_uniq:>10}   {shown}")
        card_rows.append({"field": c, "n_unique": n_uniq, "in_core": True})
    print(f"\n{'поле':<36}{'значений':>10}   примеры   (вне ядра)")
    for c in outside:
        vals = full[c].dropna()
        n_uniq = int(vals.nunique())
        if n_uniq > 8:
            shown = (f"от {vals.min():.2f} до {vals.max():.2f}, "
                     f"медиана {vals.median():.2f}")
        else:
            shown = ", ".join(str(v) for v in sorted(pd.unique(vals))[:5])
        print(f"  {c:<34}{n_uniq:>10}   {shown}")
        card_rows.append({"field": c, "n_unique": n_uniq, "in_core": False})

    n_cont_in_core = sum(1 for c in core
                         if pd.api.types.is_numeric_dtype(full[c])
                         and full[c].nunique() > 10)
    print(f"\nполей с более чем 10 значениями в ядре: {n_cont_in_core}")
    if n_cont_in_core == 0:
        print("  ВЫВОД: в ядре нет непрерывных полей — только категории и флаги.")
        print("  Значит совпадение по ядру НЕ означает совпадения записей:")
        print("  люди с одинаковым профилем категорий попадают в одну группу.")

    # --------------------------------------------------- 2. размеры групп
    title("2. размеры групп")
    keys = full[core].astype(str).agg("|".join, axis=1)
    gsize = keys.value_counts()
    n_groups = len(gsize)
    print(f"групп: {n_groups}")
    dist = gsize.value_counts().sort_index()
    print(f"{'размер':>8}{'групп':>8}{'строк':>8}")
    for size, cnt in dist.head(12).items():
        print(f"{size:>8}{int(cnt):>8}{int(cnt * size):>8}")
    if len(dist) > 12:
        print(f"  ... всего различных размеров: {len(dist)}, "
              f"максимум {int(dist.index.max())}")
    print(f"\nодиночек {int((gsize == 1).sum())}, "
          f"групп с близнецами {int((gsize > 1).sum())}")

    # порядок внутри группы: по source_row_num, иначе по индексу
    src = load_source_rows()
    if src is not None:
        order = full["customer_id"].map(src)
        if order.isna().any():
            order = order.fillna(pd.Series(np.arange(len(full)), index=full.index))
        order_name = "source_row_num"
    else:
        order = pd.Series(np.arange(len(full)), index=full.index)
        order_name = "порядок в файле"
    work = full.copy()
    work["_k"] = keys
    work["_o"] = order
    work = work.sort_values(["_k", "_o"])

    # ---------------------------- 3. главный тест: счётчики идут как +1?
    title(f"3. главный тест: счётчики внутри группы при порядке по {order_name}")
    print("ровная последовательность +1 на каждом шаге = дубль с шумом;")
    print("произвольный разброс = разные клиенты.\n")

    multi = [k for k, n in gsize.items() if n > 1]
    res = {c: {"consecutive": 0, "monotone": 0, "groups": 0,
               "total_step": 0, "exact_one": 0} for c in COUNTERS}
    sample_steps = {c: [] for c in COUNTERS}

    for c in COUNTERS:
        for g, sub in work[work["_k"].isin(set(multi))].groupby("_k", sort=False):
            vals = pd.to_numeric(sub[c], errors="coerce").to_numpy()
            if len(vals) < 2 or np.isnan(vals).any():
                continue
            d = np.diff(vals)
            res[c]["groups"] += 1
            res[c]["total_step"] += len(d)
            res[c]["exact_one"] += int((d == 1).sum())
            if (d == 1).all():
                res[c]["consecutive"] += 1
            if (d > 0).all():
                res[c]["monotone"] += 1
            if len(sample_steps[c]) < 200:
                sample_steps[c].extend(d.tolist())

    print(f"{'поле':<32}{'групп':>8}{'+1 на всех':>12}{'возрастает':>12}"
          f"{'шагов =+1':>12}")
    for c in COUNTERS:
        r = res[c]
        share_one = (r["exact_one"] / r["total_step"]) if r["total_step"] else 0.0
        print(f"  {c:<30}{r['groups']:>8}{r['consecutive']:>12}"
              f"{r['monotone']:>12}{share_one:>11.1%}")

    r_oc = res["order_count"]
    share_oc = (r_oc["exact_one"] / r_oc["total_step"]) if r_oc["total_step"] else 0.0
    print(f"\nшаг по order_count: {share_oc:.1%} ровно +1")
    if share_oc > 0.5:
        print("  ПРИЗНАК ДУБЛИРОВАНИЯ: счётчики растут ровно на единицу,")
        print("  как будто записи добавляли по одной и увеличивали счётчик.")
    else:
        print("  признаков дублирования нет: шаг не равен +1,")
        print("  счётчики меняются произвольно — это разные записи.")

    # сколько групп полностью одинаковы по всем 13 полям вне ядра
    same_outside = 0
    for g, sub in work[work["_k"].isin(set(multi))].groupby("_k", sort=False):
        if len(sub) > 1 and sub[outside].astype(str).drop_duplicates().shape[0] == 1:
            same_outside += 1
    print(f"\nгрупп, где ВСЕ строки совпадают и по 13 полям вне ядра: "
          f"{same_outside} из {len(multi)}")
    if same_outside == 0:
        print("  то есть ни одна группа не является точной копией после дедупликации")

    # ------------------------------------------------- 4. таблицы групп
    title("4. конкретные группы")
    if args.only is not None:
        target = [list(gsize.index)[args.only]] if args.only < n_groups else []
        if not target:
            print(f"  группы с номером {args.only} нет (всего {n_groups})")
            return 1
    else:
        pool = [k for k, n in gsize.items() if n > 1]
        if args.size is not None:
            pool = [k for k in pool if gsize[k] == args.size]
        if not pool:
            print("  подходящих групп нет")
            return 1
        pool_sorted = sorted(pool, key=lambda k: -gsize[k])
        big = pool_sorted[:max(1, args.groups // 2)]
        rng = np.random.default_rng(7)
        rest = [k for k in pool if k not in set(big)]
        random_pick = list(rng.choice(len(rest),
                                      size=min(len(rest), args.groups - len(big)),
                                      replace=False)) if rest else []
        target = big + [rest[i] for i in random_pick]

    for gi, g in enumerate(target):
        sub = work[work["_k"] == g]
        n_g = len(sub)
        pos = int(sub["churn"].sum())
        print(f"\n--- группа {gsize.index.get_loc(g)} "
              f"(размер {n_g}, уходов {pos} из {n_g}) ---")
        show = sub.head(args.rows)
        cols = ["customer_id", "_o"] + outside + ["churn"]
        tbl = show[cols].rename(columns={"_o": order_name})
        with pd.option_context("display.width", 200,
                               "display.max_columns", 30,
                               "display.float_format", lambda v: f"{v:.2f}"):
            print(tbl.to_string(index=False))
        if n_g > args.rows:
            print(f"  ... ещё {n_g - args.rows} строк")

    # --------------------------------------------------------- 5. итог
    title("5. итог")
    print(f"ядро: {len(core)} полей, непрерывных в нём {n_cont_in_core}")
    print(f"групп: {n_groups}, с близнецами {len(multi)}, "
          f"максимум {int(gsize.max())}")
    print(f"шаг order_count = +1: {share_oc:.1%}")
    print(f"групп с полным совпадением и по 13 полям вне ядра: {same_outside}")
    print()
    if n_cont_in_core == 0 and share_oc < 0.5:
        print("СХЛОПЫВАНИЕ 5074 → 2006 НЕ ЯВЛЯЕТСЯ ДЕДУПЛИКАЦИЕЙ:")
        print("  ядро — категориальный профиль, а не отпечаток записи;")
        print("  внутри группы счётчики меняются произвольно.")
        print("  2006 профилей — это слой категориальных страт, а не клиенты.")
    elif share_oc >= 0.5:
        print("ПРИЗНАКИ ДУБЛИРОВАНИЯ ЕСТЬ: счётчики растут ровно на +1.")
        print("  Тогда строки в группе — копии одной записи с испорченными")
        print("  счётчиками, и схлопывание оправдано.")
    else:
        print("однозначного вывода нет — смотреть таблицы выше.")

    out = pd.DataFrame(card_rows)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nзаписано: {OUT_CSV.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
