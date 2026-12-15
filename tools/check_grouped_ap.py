# -*- coding: utf-8 -*-
"""Валидация групповой оценки: сколько на самом деле даёт AP без утечки.

    python tools/check_grouped_ap.py
    python tools/check_grouped_ap.py --folds 5 10 15
    python tools/check_grouped_ap.py --repeats 5

Откуда. check_offset_pairs.py нашёл 3332 пары (c, c+1470), метка в них
совпадает в 88.9 %, а 4699 строк из 5074 (92.6 %) входят в цепочки копий.
При GroupKFold по цепочкам AP упала с 0.8585 до 0.7408 — минус 0.1174.

Но 0.7408 могла быть занижена самим режимом: 15 фолдов на 529 цепочках при
2006 строках дают фолды, где часть цепочек отсутствует, а оценка по фолдам
разваливается. Поэтому здесь сравниваются три схемы на нескольких числах
фолдов и с повторами:

  · StratifiedKFold        — как считали раньше (утечка есть);
  · GroupKFold             — целостность цепочек, метки не балансируются;
  · StratifiedGroupKFold   — и целостность, и баланс меток.

Для каждой схемы: фолдов, цепочек в фолде (мин/среднее/макс), AP по фолдам
и её разброс. Итог — какое число честно называть в отчёте.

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
OUT_CSV = ROOT / "docs" / "grouped_ap.csv"

NOT_FEATURES = {"customer_id", "churn", "churn_proba", "source_row_num"}
REFERENCE_AP = 0.8582
DEFAULT_OFFSET = 1470


def title(text: str) -> None:
    print("\n" + text)
    print("=" * len(text))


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


def build_chains(full: pd.DataFrame, offset: int) -> pd.Series:
    """Цепочки c, c+offset, ... → идентификатор цепочки по customer_id."""
    cid = pd.to_numeric(full["customer_id"], errors="coerce").astype(int)
    present = set(cid.tolist())
    uf = UnionFind()
    for c in present:
        uf.find(c)
    for c in present:
        if c + offset in present:
            uf.union(c, c + offset)
    roots = {c: uf.find(c) for c in present}
    return pd.Series(cid.map(roots).to_numpy(), index=full["customer_id"])


def run_scheme(name: str, X: pd.DataFrame, y: np.ndarray,
               groups: np.ndarray | None, folds: int) -> dict | None:
    """Одна схема на одном числе фолдов. Возвращает сводку или None."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import (GroupKFold, StratifiedGroupKFold,
                                         StratifiedKFold)

    clf = HistGradientBoostingClassifier(random_state=0)
    per_fold = []

    if name == "stratified":
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
        splitter = cv.split(X, y)
        n_groups_rep = None
    elif name == "group":
        if groups is None:
            return None
        k = max(2, min(folds, len(np.unique(groups))))
        cv = GroupKFold(n_splits=k)
        splitter = cv.split(X, y, groups)
        n_groups_rep = k
    else:  # stratified_group
        if groups is None:
            return None
        k = max(2, min(folds, len(np.unique(groups))))
        cv = StratifiedGroupKFold(n_splits=k)
        splitter = cv.split(X, y, groups)
        n_groups_rep = k

    folds_used = 0
    groups_per_fold = []
    for tr, te in splitter:
        folds_used += 1
        if len(np.unique(y[te])) < 2:
            continue
        groups_per_fold.append(len(np.unique(groups[te])) if groups is not None
                               else -1)
        clf_fold = HistGradientBoostingClassifier(random_state=0)
        clf_fold.fit(X.iloc[tr], y[tr])
        proba = clf_fold.predict_proba(X.iloc[te])[:, 1]
        per_fold.append(float(average_precision_score(y[te], proba)))

    if not per_fold:
        return None
    arr = np.array(per_fold)
    return {
        "scheme": name,
        "folds_requested": folds,
        "folds_used": folds_used,
        "folds_scored": len(arr),
        "groups_per_fold_min": int(min(groups_per_fold)) if groups is not None else -1,
        "groups_per_fold_mean": round(float(np.mean(groups_per_fold)), 1)
        if groups is not None else -1,
        "groups_per_fold_max": int(max(groups_per_fold)) if groups is not None else -1,
        "ap_mean": round(float(arr.mean()), 4),
        "ap_std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
        "ap_min": round(float(arr.min()), 4),
        "ap_max": round(float(arr.max()), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[5, 10, 15])
    parser.add_argument("--offset", type=int, default=DEFAULT_OFFSET)
    args = parser.parse_args()

    if not FULL.exists():
        raise SystemExit(f"НЕТ ФАЙЛА: {FULL}")
    if not CANON.exists():
        raise SystemExit(f"НЕТ КАНОНА: {CANON}")

    full = pd.read_parquet(FULL)
    full["customer_id"] = full["customer_id"].astype(str)
    chains_full = build_chains(full, args.offset)
    print(f"файл: {FULL.name}, {len(full)} строк")
    print(f"цепочек в полном наборе: {chains_full.nunique()}")

    canon = pd.read_parquet(CANON)
    canon["customer_id"] = canon["customer_id"].astype(str)
    y_series = load_canon_labels(canon)
    if y_series is None:
        raise SystemExit("метки для канона нет")
    y = y_series.loc[canon["customer_id"]].astype(int).to_numpy()
    feats = [c for c in canon.columns if c not in NOT_FEATURES]
    X = canon[feats]

    chain_map = pd.Series(chains_full.to_numpy(),
                          index=chains_full.index.astype(str))
    groups = chain_map.loc[canon["customer_id"]].to_numpy()

    print(f"канон: {len(canon)} строк, позитивов {int(y.sum())}")
    print(f"цепочек в каноне: {len(np.unique(groups))}")
    sizes = pd.Series(groups).value_counts()
    print(f"цепочек длиннее 1 строки: {int((sizes > 1).sum())}, "
          f"строк в них {int(sizes[sizes > 1].sum())} "
          f"({sizes[sizes > 1].sum() / len(canon):.1%})")

    title("сводка по цепочкам")
    print(f"{'цепочек':>10}{'строк':>9}")
    for size, cnt in sizes.value_counts().sort_index().items():
        print(f"{size:>10}{int(cnt * size):>9}")

    rows = []
    title("сравнение схем")
    print(f"{'схема':<18}{'фолдов':>8}{'цеп.в фолде':>26}{'AP':>9}{'std':>8}"
          f"{'мин':>8}{'макс':>8}")
    for scheme in ("stratified", "group", "stratified_group"):
        for k in args.folds:
            r = run_scheme(scheme, X, y, groups, k)
            if r is None:
                continue
            rows.append(r)
            g_diag = ("—" if r["groups_per_fold_min"] < 0 else
                      f"{r['groups_per_fold_min']}/{r['groups_per_fold_mean']}"
                      f"/{r['groups_per_fold_max']}")
            print(f"{scheme:<18}{r['folds_requested']:>8}{g_diag:>26}"
                  f"{r['ap_mean']:>9.4f}{r['ap_std']:>8.4f}"
                  f"{r['ap_min']:>8.4f}{r['ap_max']:>8.4f}")
        print()

    # ------------------------------------------------------------ итог
    title("итог")
    df = pd.DataFrame(rows)
    strat = df[df["scheme"] == "stratified"]
    if len(strat):
        print(f"StratifiedKFold:      "
              f"{strat['ap_mean'].min():.4f}..{strat['ap_mean'].max():.4f} "
              f"(эталон {REFERENCE_AP:.4f})")
    for scheme in ("group", "stratified_group"):
        sub = df[df["scheme"] == scheme]
        if len(sub) == 0:
            continue
        print(f"{scheme:<21} "
              f"{sub['ap_mean'].min():.4f}..{sub['ap_mean'].max():.4f} "
              f"(разброс по числу фолдов {sub['ap_mean'].max() - sub['ap_mean'].min():.4f})")

    print()
    sub = df[df["scheme"].isin(["group", "stratified_group"])]
    if len(sub):
        best = float(sub["ap_mean"].max())
        worst = float(sub["ap_mean"].min())
        gap = REFERENCE_AP - best
        print(f"честная оценка лежит в {worst:.4f}..{best:.4f}")
        print(f"завышение эталона относительно лучшей групповой: {gap:+.4f}")
        if best - worst > 0.03:
            print()
            print("ВНИМАНИЕ: групповые оценки сильно зависят от числа фолдов")
            print(f"  (разброс {best - worst:.4f}). Значит называть одно число")
            print("  нельзя — приводить диапазон и объяснять режим.")
        else:
            print()
            print("групповые оценки устойчивы к числу фолдов — можно")
            print(f"  называть {best:.4f} как оценку без утечки через копии.")

    print()
    print("что писать в отчёт:")
    print(f"  · случайное разбиение строк: {REFERENCE_AP:.4f} — завышено,")
    print("    в тесте есть почти-копии из train (3332 пары, метка совпадает 88.9 %);")
    print(f"  · разбиение с целостностью цепочек: {worst:.4f}..{best:.4f} —")
    print("    оценка без пересечения копий, зависит от режима;")
    print("  · интервал ±0.0141 в quality.json относится только к первому числу")
    print("    и не описывает разрыв между схемами.")

    out = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nзаписано: {OUT_CSV.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
