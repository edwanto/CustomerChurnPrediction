# -*- coding: utf-8 -*-
"""Блочный сдвиг: есть ли в данных дублированный блок.

    python tools/check_block_offset.py
    python tools/check_block_offset.py --max-diff 2
    python tools/check_block_offset.py --show 10

Откуда вопрос. inspect_group.py показал: ядро (24 поля) — чисто
категориальное, непрерывных полей 0, шаг +1 только в 27 % случаев. Значит
2006 групп — это СТРАТЫ по категориальному профилю, а не дубли записей.

Но в таблицах групп повторялось одно смещение customer_id:

    51108 -> 52578   разница 1470
    51026 -> 52496   разница 1470
    51059 -> 52529   разница 1470
    51228 -> 52698   разница 1470
    51001 -> 52471   разница 1470

и такие пары различались ОДНИМ счётчиком при совпадении остальных 12 полей
вне ядра и всей метки. Похоже на дублированный блок с небольшим шумом.

Что проверяем:
  1. точные дубли по всем 37 признакам — их быть не должно;
  2. пары, совпадающие по 12 из 13 полей вне ядра, отдельно внутри страты
     и между стратами;
  3. распределение разниц customer_id у таких пар: одно смещение или много;
  4. структура customer_id: сплошной диапазон или блоки с разрывами.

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
OUT_CSV = ROOT / "docs" / "block_offset.csv"

CORE_DROP = [
    "tenure", "tenure_is_null", "flag_tenure_new", "flag_tenure_loyal",
    "day_since_last_order", "order_amount_hike_fromlast_year",
    "order_count", "coupon_used", "hour_spend_on_app", "warehouse_to_home",
    "number_of_device_registered", "number_of_address", "cashback_amount",
]

NOT_FEATURES = {"customer_id", "churn", "churn_proba", "source_row_num"}

# известное смещение из inspect_group.py
KNOWN_OFFSET = 1470


def title(text: str) -> None:
    print("\n" + text)
    print("=" * len(text))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-diff", type=int, default=1,
                        help="сколько полей вне ядра разрешено различить")
    parser.add_argument("--show", type=int, default=8, help="примеров пар")
    args = parser.parse_args()

    if not FULL.exists():
        raise SystemExit(f"НЕТ ФАЙЛА: {FULL}\n"
                         f"  сначала: python tools/export_full_features.py")

    df = pd.read_parquet(FULL)
    df["customer_id"] = df["customer_id"].astype(str)
    cid_num = pd.to_numeric(df["customer_id"], errors="coerce")
    y = df["churn"].astype(int).to_numpy()
    feats = [c for c in df.columns if c not in NOT_FEATURES]
    core = [c for c in feats if c not in CORE_DROP]
    outside = [c for c in feats if c in CORE_DROP]
    n = len(df)

    print(f"файл: {FULL.name}, {n} строк")
    print(f"ядро {len(core)}, вне ядра {len(outside)}")
    print(f"разрешено различий вне ядра: {args.max_diff}")

    core_key = df[core].astype(str).agg("|".join, axis=1)
    stratum = pd.factorize(core_key)[0]
    n_strata = int(stratum.max()) + 1
    print(f"страт: {n_strata}, строк: {n}")

    # ---------------------------------------------- 1. точные дубли по 37
    title("1. точные дубли по всем 37 признакам")
    dup_all = df.duplicated(subset=feats, keep=False).sum()
    print(f"строк, входящих в полный дубль: {int(dup_all)}")
    if dup_all == 0:
        print("  точных дублей нет — все строки уникальны по признакам")

    # ------------------------------- 2. пары, различающиеся одним полем
    title(f"2. пары, совпадающие по {len(outside) - args.max_diff} из "
          f"{len(outside)} полей вне ядра")
    print("ищем через исключение по одному полю: хеш остальных 12 совпадает")

    pairs = []  # (i, j, differing_field)
    for k, col in enumerate(outside):
        if args.max_diff != 1:
            break
        rest = [c for c in outside if c != col]
        h = df[rest].astype(str).agg("|".join, axis=1)
        for _, idxs in pd.Series(np.arange(n), index=h).groupby(level=0, sort=False):
            arr = idxs.to_numpy()
            if len(arr) < 2:
                continue
            if len(arr) > 60:  # защита от взрыва на низкокардинальных полях
                arr = arr[:60]
            for a in range(len(arr)):
                for b in range(a + 1, len(arr)):
                    i, j = int(arr[a]), int(arr[b])
                    # различие ровно по col? проверяем остальные поля тоже
                    if df.loc[i, col] == df.loc[j, col]:
                        continue  # полностью совпали — это другой случай
                    pairs.append((i, j, col))

    print(f"найдено пар: {len(pairs)}")

    if args.max_diff != 1:
        print(f"  режим --max-diff {args.max_diff} не реализован: "
              f"считать пары по всем наборам различий дорого")
        print("  запускайте с --max-diff 1 (по умолчанию)")

    if not pairs:
        print("  таких пар нет")
        pd.DataFrame().to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
        return 0

    same = [(i, j, c) for i, j, c in pairs if stratum[i] == stratum[j]]
    cross = [(i, j, c) for i, j, c in pairs if stratum[i] != stratum[j]]
    print(f"  внутри одной страты: {len(same)}")
    print(f"  между разными стратами: {len(cross)}")

    # --------------------------------------------- 3. смещения customer_id
    title("3. смещения customer_id у пар между разными стратами")
    if not cross:
        print("  пар между стратами нет")
        offsets = np.array([])
    else:
        diffs = []
        for i, j, c in cross:
            a, b = cid_num.iloc[i], cid_num.iloc[j]
            if pd.isna(a) or pd.isna(b):
                continue
            diffs.append((abs(int(b - a)), i, j, c))
        offsets = np.array([d[0] for d in diffs])
        print(f"  пар с числовым customer_id: {len(offsets)}")
        uniq, cnt = np.unique(offsets, return_counts=True)
        order = np.argsort(-cnt)
        print(f"\n  {'смещение':>10}{'пар':>8}{'доля':>8}")
        for t in order[:12]:
            print(f"  {int(uniq[t]):>10}{int(cnt[t]):>8}{cnt[t] / len(offsets):>8.1%}")
        if len(uniq) > 12:
            print(f"  ... различных смещений: {len(uniq)}")
        hit = int((offsets == KNOWN_OFFSET).sum())
        print(f"\n  смещение {KNOWN_OFFSET}: {hit} пар "
              f"({hit / len(offsets):.1%})")
        if hit / len(offsets) > 0.5:
            print("  ОДНО СМЕЩЕНИЕ ДОМИНИРУЕТ — это блочная копия с шумом")
        elif len(uniq) == 1:
            print("  смещение единственное — блочная копия, но пар мало")
        else:
            print("  смещений много — признак совпадения категориальных")
            print("  профилей, а не копирования блока")

    # примеры
    if cross:
        title(f"4. примеры пар между стратами (до {args.show})")
        for i, j, c in cross[:args.show]:
            print(f"\n  различие по: {c}")
            print(f"  {'customer_id':<12}{'страта':>8}   {c:<32}{'churn':>7}")
            for r in (i, j):
                print(f"  {df.loc[r, 'customer_id']:<12}"
                      f"{stratum[r]:>8}   {str(float(df.loc[r, c])):<32}"
                      f"{int(y[r]):>7}")
            a, b = cid_num.iloc[i], cid_num.iloc[j]
            print(f"  смещение customer_id: {abs(int(b - a))}")

    # ------------------------------------------- 5. структура customer_id
    title("5. структура customer_id")
    cs = np.sort(cid_num.dropna().to_numpy().astype(int))
    print(f"минимум {cs.min()}, максимум {cs.max()}, "
          f"размах {cs.max() - cs.min()}, строк {len(cs)}")
    gaps = np.diff(cs)
    print(f"разрывов > 1: {int((gaps > 1).sum())}")
    if (gaps > 1).any():
        big = np.sort(gaps[gaps > 1])[::-1][:8]
        print(f"крупнейшие разрывы: {[int(g) for g in big]}")
        print(f"полнота диапазона: {len(cs) / (cs.max() - cs.min() + 1):.1%}")

    # ------------------------------------------------------------ итог
    title("6. итог")
    print(f"точных дублей по 37 признакам: {int(dup_all)}")
    print(f"пар с различием в одном поле вне ядра: {len(pairs)}")
    print(f"  внутри страты: {len(same)}, между стратами: {len(cross)}")
    if len(offsets):
        uniq, cnt = np.unique(offsets, return_counts=True)
        top = uniq[int(np.argmax(cnt))]
        share = cnt.max() / len(offsets)
        print(f"  частое смещение {int(top)}: {share:.1%} пар")
    print()
    if dup_all > 0:
        print("В ДАННЫХ ЕСТЬ ТОЧНЫЕ ДУБЛИ — разбирать отдельно")
    elif len(cross) and len(offsets) and cnt.max() / len(offsets) > 0.5:
        print("ПРИЗНАК БЛОЧНОЙ КОПИИ: большинство почти-одинаковых пар")
        print(f"  между стратами имеют одно смещение customer_id.")
        print("  Это надо назвать в EDA: часть строк — копии с одним")
        print("  изменённым счётчиком, и они попадают в разные страты.")
    else:
        print("БЛОЧНОЙ КОПИИ НЕ ПОДТВЕРЖДЕНО.")
        print("  Почти-одинаковые пары есть, но смещения не группируются")
        print("  вокруг одного значения — это совпадение категориальных")
        print("  профилей у разных людей, а не копирование блока.")
        print("  Тогда 5 совпадений по 1470 из inspect_group.py — случайность")
        print("  на выборочном показе 6 групп, а не закономерность.")

    out = pd.DataFrame({"offset": offsets if len(offsets) else []})
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nзаписано: {OUT_CSV.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
