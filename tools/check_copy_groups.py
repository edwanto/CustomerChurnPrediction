# -*- coding: utf-8 -*-
"""Группы копий по прямым парам: контроль смещений и честная оценка.

    python tools/check_copy_groups.py
    python tools/check_copy_groups.py --max-diff 2 --folds 5 10 15
    python tools/check_copy_groups.py --null-offsets 30

Что было раньше и что здесь исправляется
----------------------------------------
1. Число пар (c, c+1470) = 3332 оказалось не уликой: при плотности
   5074/5630 = 0.9012 ожидание для произвольного смещения
   4160 * 0.9012^2 = 3379. Поэтому здесь смещение 1470 сравнивается
   с контрольными смещениями (1471, 2000, 700) и со случайными: если
   1470 не выделяется по СОДЕРЖАНИЮ пар, копирования нет.

2. Цепочки строились транзитивным замыканием по ВСЕМ связям +1470.
   При сдвиге 1470 и размахе 5630 максимальная цепочка 4, поэтому
   4699 строк (92.6 %) попадали в цепочки по арифметике, а не из-за
   копий. Здесь замыкание идёт ТОЛЬКО по «сильным» рёбрам (различие
   не больше --max-diff полей), то есть по проверенным копиям.
   Замечание: замыкание всё равно нужно, иначе не получить разбиение
   на непересекающиеся группы. Ограничение — в наборе рёбер.

3. AP считалась как среднее по фолдам, что на 0.009 оптимистичнее
   эталона. Здесь считается AP на СКЛЕЕННЫХ внефолдовых баллах —
   тот же estimator, что дал 0.8582.

Только чтение.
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
CANON = ROOT / "data" / "processed" / "features_dedup.parquet"
OUT_CSV = ROOT / "docs" / "copy_groups_ap.csv"
OUT_OFF = ROOT / "docs" / "copy_groups_offsets.csv"

NOT_FEATURES = {"customer_id", "churn", "churn_proba", "source_row_num"}
REFERENCE_AP = 0.8582
MAIN_OFFSET = 1470
CONTROL_OFFSETS = [1471, 2000, 700]


def title(text: str) -> None:
    print("\n" + text)
    print("=" * len(text))


# --------------------------------------------------------------- служебное
class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def find(self, x: int) -> int:
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def load_canon_labels(canon: pd.DataFrame) -> pd.Series | None:
    if "churn" in canon.columns:
        return pd.Series(canon["churn"].astype(int).to_numpy(),
                         index=canon["customer_id"].to_numpy())
    for path in sorted((ROOT / "data" / "raw").glob("*.xlsx")):
        try:
            sheets = pd.ExcelFile(path).sheet_names
        except Exception:  # noqa: BLE001
            continue
        sheet = next((s for s in sheets if "comm" in s.lower()), None)
        if sheet is None:
            continue
        src = pd.read_excel(path, sheet_name=sheet)
        col_id = next((c for c in src.columns if str(c).lower() == "customerid"), None)
        col_y = next((c for c in src.columns if str(c).lower() == "churn"), None)
        if col_id is None or col_y is None:
            continue
        src = src[[col_id, col_y]].rename(columns={col_id: "cid", col_y: "y"})
        src["cid"] = src["cid"].astype(str).str.strip()
        src = src.dropna().drop_duplicates("cid", keep="first")
        m = canon.assign(cid=canon["customer_id"]).merge(src, on="cid", how="left")
        print(f"метка канона: {path.name} [{sheet}], "
              f"не найдено для {int(m['y'].isna().sum())}")
        return pd.Series(m["y"].astype(int).to_numpy(),
                         index=canon["customer_id"].to_numpy())
    return None


def pairs_for_offset(cid: np.ndarray, pos: dict[int, int], offset: int) -> np.ndarray:
    """Индексы пар (i, j) с customer_id[j] = customer_id[i] + offset."""
    out = []
    for c, i in pos.items():
        j = pos.get(c + offset)
        if j is not None:
            out.append((i, j))
    return np.array(out, dtype=int) if out else np.empty((0, 2), dtype=int)


def stats_for_pairs(Xstr: np.ndarray, y: np.ndarray, pairs: np.ndarray) -> dict:
    """Различия по признакам и совпадение метки для набора пар."""
    if len(pairs) == 0:
        return {"pairs": 0}
    a, b = pairs[:, 0], pairs[:, 1]
    diff = (Xstr[a] != Xstr[b]).sum(axis=1)
    same_label = int((y[a] == y[b]).sum())
    return {
        "pairs": int(len(pairs)),
        "median_diff": float(np.median(diff)),
        "mean_diff": round(float(diff.mean()), 2),
        "le1": int((diff <= 1).sum()),
        "le2": int((diff <= 2).sum()),
        "le2_share": round(float((diff <= 2).mean()), 4),
        "exact": int((diff == 0).sum()),
        "label_same": same_label,
        "label_share": round(same_label / len(pairs), 4),
    }


def oof_ap(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray | None,
           folds: int, name: str) -> tuple[float, int, float]:
    """AP на склеенных внефолдовых баллах + std по фолдам."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import (GroupKFold, StratifiedKFold,
                                         cross_val_predict)

    if groups is None:
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
        proba = cross_val_predict(HistGradientBoostingClassifier(random_state=0),
                                  X, y, cv=cv, method="predict_proba")[:, 1]
        ap = float(average_precision_score(y, proba))
        return ap, folds, float("nan")

    k = max(2, min(folds, len(np.unique(groups))))
    cv = GroupKFold(n_splits=k)
    per_fold = []
    proba_all = np.zeros(len(y))
    for tr, te in cv.split(X, y, groups):
        from sklearn.ensemble import HistGradientBoostingClassifier as H
        m = H(random_state=0)
        m.fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[te])[:, 1]
        proba_all[te] = p
        per_fold.append(float(average_precision_score(y[te], p)))
    ap = float(average_precision_score(y, proba_all))
    std = float(np.std(per_fold, ddof=1)) if len(per_fold) > 1 else float("nan")
    return ap, k, std


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-diff", type=int, default=2,
                        help="порог различающихся полей для «сильного» ребра")
    parser.add_argument("--folds", type=int, nargs="+", default=[5, 10, 15])
    parser.add_argument("--null-offsets", type=int, default=30,
                        help="сколько случайных смещений для контроля")
    args = parser.parse_args()

    if not FULL.exists() or not CANON.exists():
        raise SystemExit("нужны features_full.parquet и features_dedup.parquet")

    full = pd.read_parquet(FULL)
    full["customer_id"] = full["customer_id"].astype(str)
    y_all = full["churn"].astype(int).to_numpy()
    feats = [c for c in full.columns if c not in NOT_FEATURES]
    n = len(full)

    cid = pd.to_numeric(full["customer_id"], errors="coerce").astype(int).to_numpy()
    pos = {int(c): i for i, c in enumerate(cid)}
    Xstr = full[feats].astype(str).to_numpy()

    print(f"файл: {FULL.name}, {n} строк, признаков {len(feats)}")
    print(f"customer_id: {cid.min()}..{cid.max()}, "
          f"плотность {n / (cid.max() - cid.min() + 1):.4f}")
    p_pos = float(y_all.mean())
    print(f"доля ухода: {p_pos:.4f}; ожидаемое совпадение метки у случайной пары "
          f"{p_pos ** 2 + (1 - p_pos) ** 2:.4f}")

    # -------------------------------- 1. контроль смещений по содержанию
    title("1. контроль смещений: особенное ли 1470")
    print(f"{'смещение':>10}{'пар':>8}{'медиана':>9}{'≤2 поля':>10}"
          f"{'доля':>8}{'метка':>8}{'доля':>8}")

    offsets = [MAIN_OFFSET] + CONTROL_OFFSETS
    rows_off = []
    for off in offsets:
        st = stats_for_pairs(Xstr, y_all, pairs_for_offset(cid, pos, off))
        if st["pairs"] == 0:
            print(f"{off:>10}{0:>8}  нет пар")
            continue
        print(f"{off:>10}{st['pairs']:>8}{st['median_diff']:>9.1f}"
              f"{st['le2']:>10}{st['le2_share']:>8.1%}"
              f"{st['label_same']:>8}{st['label_share']:>8.1%}")
        rows_off.append({"offset": off, **st})

    # случайные смещения — нулевое распределение
    rng = np.random.default_rng(2026)
    pool = rng.integers(50, 4000, size=args.null_offsets)
    null_rows = []
    for off in pool:
        st = stats_for_pairs(Xstr, y_all, pairs_for_offset(cid, pos, int(off)))
        if st["pairs"]:
            null_rows.append(st)
    if null_rows:
        nd = np.array([r["median_diff"] for r in null_rows])
        nl = np.array([r["le2_share"] for r in null_rows])
        ns = np.array([r["label_share"] for r in null_rows])
        print(f"\nслучайные смещения ({len(null_rows)} шт):")
        print(f"  медиана различий: {nd.mean():.1f} ± {nd.std(ddof=1):.1f} "
              f"(от {nd.min():.0f} до {nd.max():.0f})")
        print(f"  доля пар с ≤2 различиями: {nl.mean():.3%} ± {nl.std(ddof=1):.3%}")
        print(f"  совпадение метки: {ns.mean():.3f} ± {ns.std(ddof=1):.3f}")

    # ---------------------------- 2. сильные рёбра и группы по ним
    title(f"2. группы только по сильным рёбрам (различие ≤ {args.max_diff})")
    main_pairs = pairs_for_offset(cid, pos, MAIN_OFFSET)
    a, b = main_pairs[:, 0], main_pairs[:, 1]
    diff = (Xstr[a] != Xstr[b]).sum(axis=1)
    strong = main_pairs[diff <= args.max_diff]
    print(f"всех пар +{MAIN_OFFSET}: {len(main_pairs)}")
    print(f"сильных (≤{args.max_diff} различий): {len(strong)} "
          f"({len(strong) / len(main_pairs):.1%})")
    print(f"  из них с 0 различий: {int((diff == 0).sum())}")
    print(f"  с 1 различием:      {int((diff == 1).sum())}")
    print(f"  с 2 различиями:     {int((diff == 2).sum())}")

    uf = UnionFind()
    for c in pos:
        uf.find(c)
    for i, j in strong:
        uf.union(int(cid[i]), int(cid[j]))
    roots_full = np.array([uf.find(int(c)) for c in cid])
    sizes_full = pd.Series(roots_full).value_counts()
    print(f"\nгрупп (цепочек) по сильным рёбрам: {len(sizes_full)}")
    print(f"  из них длиннее 1: {int((sizes_full > 1).sum())}")
    print(f"  максимальная: {int(sizes_full.max())}")
    print(f"  строк в группах длиннее 1: "
          f"{int(sizes_full[sizes_full > 1].sum())} "
          f"({sizes_full[sizes_full > 1].sum() / n:.1%})")

    # ------------------------- 3. те же группы в каноне
    title("3. группы копий в каноне (2006 строк)")
    canon = pd.read_parquet(CANON)
    canon["customer_id"] = canon["customer_id"].astype(str)
    y_ser = load_canon_labels(canon)
    if y_ser is None:
        raise SystemExit("меток для канона нет")
    y = y_ser.loc[canon["customer_id"]].astype(int).to_numpy()
    c_feats = [c for c in canon.columns if c not in NOT_FEATURES]
    X = canon[c_feats]

    chain = pd.Series(roots_full, index=[str(v) for v in cid])
    groups = chain.loc[canon["customer_id"]].to_numpy()
    csizes = pd.Series(groups).value_counts()
    print(f"цепочек в каноне: {len(csizes)}")
    print(f"  длиннее 1: {int((csizes > 1).sum())}, "
          f"строк в них {int(csizes[csizes > 1].sum())} "
          f"({csizes[csizes > 1].sum() / len(canon):.1%})")
    print(f"{'размер':>8}{'цепочек':>10}{'строк':>8}")
    for size, cnt in csizes.value_counts().sort_index().head(8).items():
        print(f"{size:>8}{int(cnt):>10}{int(cnt * size):>8}")

    # ------------------------------------------- 4. честная оценка (OOF)
    title("4. AP на склеенных внефолдовых баллах")
    print(f"{'схема':<22}{'фолдов':>8}{'групп':>8}{'OOF AP':>10}{'std':>8}")
    rows_ap = []
    for k in args.folds:
        ap, kk, sd = oof_ap(X, y, None, k, "stratified")
        print(f"{'StratifiedKFold':<22}{kk:>8}{'—':>8}{ap:>10.4f}"
              f"{'—':>8}")
        rows_ap.append({"scheme": "stratified", "folds": kk,
                        "oof_ap": round(ap, 4), "std": None})

    for k in args.folds:
        ap, kk, sd = oof_ap(X, y, groups, k, "group")
        print(f"{'GroupKFold(копии)':<22}{kk:>8}{len(np.unique(groups)):>8}"
              f"{ap:>10.4f}{sd:>8.4f}")
        rows_ap.append({"scheme": "group_copies", "folds": kk,
                        "oof_ap": round(ap, 4), "std": round(sd, 4)})

    # ------------------------------------------------------------- итог
    title("5. итог")
    if rows_off:
        main = rows_off[0]
        print(f"пары +{MAIN_OFFSET}: {main['pairs']}, "
              f"медиана различий {main['median_diff']:.1f}, "
              f"≤2 поля {main['le2_share']:.1%}, "
              f"метка совпадает {main['label_share']:.1%}")
    if null_rows:
        print(f"случайные смещения: медиана различий {nd.mean():.1f}, "
              f"≤2 поля {nl.mean():.3%}, "
              f"метка {ns.mean():.3f}")
        print()
        if nd.mean() - (rows_off[0]["median_diff"] if rows_off else 0) > 3:
            print("СМЕЩЕНИЕ 1470 ОСОБЕННОЕ: различий в парах в разы меньше,")
            print("  чем у случайного смещения. Это копирование, а не плотность.")
        else:
            print("смещение 1470 не выделяется по числу различий —")
            print("  похоже на плотность данных, а не на копирование.")

    strat = [r for r in rows_ap if r["scheme"] == "stratified"]
    grp = [r for r in rows_ap if r["scheme"] == "group_copies"]
    if grp:
        lo = min(r["oof_ap"] for r in grp)
        hi = max(r["oof_ap"] for r in grp)
        print()
        print(f"OOF AP с целостностью групп копий: {lo:.4f}..{hi:.4f}")
        print(f"OOF AP со случайным разбиением:   "
              f"{min(r['oof_ap'] for r in strat):.4f}.."
              f"{max(r['oof_ap'] for r in strat):.4f}")
        print(f"эталон в quality.json:            {REFERENCE_AP:.4f}")
        print(f"разница лучшей групповой и эталона: "
              f"{hi - REFERENCE_AP:+.4f}")
        print()
        if hi - REFERENCE_AP < -0.02:
            print("ИТОГ: эталон завышен из-за копий. В отчёт идёт оценка")
            print(f"  с целостностью групп: около {hi:.4f} (± режим),")
            print("  а 0.8582 — как значение при случайном разбиении строк.")
        else:
            print("ИТОГ: при строгих рёбрах разница невелика. Копии есть,")
            print("  но на AP влияют слабее, чем показывал транзитивный")
            print("  вариант: там связи были наведёнными.")

    pd.DataFrame(rows_ap).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    all_off = rows_off + [{"offset": "random_mean",
                           "pairs": int(np.mean([r["pairs"] for r in null_rows]))
                           if null_rows else 0,
                           "median_diff": round(float(nd.mean()), 2)
                           if null_rows else None,
                           "le2_share": round(float(nl.mean()), 4)
                           if null_rows else None,
                           "label_share": round(float(ns.mean()), 4)
                           if null_rows else None}]
    pd.DataFrame(all_off).to_csv(OUT_OFF, index=False, encoding="utf-8-sig")
    print(f"\nзаписано: {OUT_CSV.relative_to(ROOT)}")
    print(f"          {OUT_OFF.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
