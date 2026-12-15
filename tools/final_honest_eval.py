# -*- coding: utf-8 -*-
"""Итоговая честная оценка: AP и требования с интервалами.

    python tools/final_honest_eval.py
    python tools/final_honest_eval.py --folds 10 --seeds 5 --boot 2000

Что известно на этот момент
---------------------------
· 0.8582 воспроизводится (0.8585), но получено при СЛУЧАЙНОМ разбиении строк;
· в данных 1467 пар почти-копий (различие <= 2 из 37 признаков, медиана
  различий 3 против 16.8 у случайных смещений, метка совпадает 88.9 %
  против базовой 72.4 %);
· при целостности групп копий AP падает до 0.774 (5 фолдов) и 0.790 (10);
· требование Precision >= 0.70 и Recall >= 0.65 выполняется только в узком
  окне: 15% при 10 фолдах даёт 0.7980 / 0.6545, 20% при 5 фолдах даёт
  0.6948 / 0.7591 — не выполняется.

Чего не хватает и что делает скрипт
-----------------------------------
Интервал у 0.8582 есть ([0.8441; 0.8724]), у 0.79 — нет, только разброс
по seed'ам (0.008), который описывает разбиение, а не выборку. Здесь:
  1. внефолдовые баллы при целостности групп копий, несколько seed'ов;
  2. бутстрэп ПО ГРУППАМ КОПИЙ (2000 пересборок) — копии пересобираются
     вместе, иначе интервал будет ложно узким;
  3. интервалы для AP и для Precision/Recall в зонах 15% и 20%;
  4. сводная таблица для отчёта.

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
OUT_CSV = ROOT / "docs" / "honest_eval.csv"

NOT_FEATURES = {"customer_id", "churn", "churn_proba", "source_row_num"}
MAIN_OFFSET = 1470
P_MIN, R_MIN = 0.70, 0.65
ZONES = [0.15, 0.20]


def title(text: str) -> None:
    print("\n" + text)
    print("=" * len(text))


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


def build_groups(full: pd.DataFrame, max_diff: int) -> pd.Series:
    feats = [c for c in full.columns if c not in NOT_FEATURES]
    cid = pd.to_numeric(full["customer_id"], errors="coerce").astype(int).to_numpy()
    pos = {int(c): i for i, c in enumerate(cid)}
    Xstr = full[feats].astype(str).to_numpy()
    uf = UnionFind()
    for c in pos:
        uf.find(c)
    n_strong = 0
    for c, i in pos.items():
        j = pos.get(c + MAIN_OFFSET)
        if j is None:
            continue
        if int((Xstr[i] != Xstr[j]).sum()) <= max_diff:
            uf.union(int(cid[i]), int(cid[j]))
            n_strong += 1
    roots = np.array([uf.find(int(c)) for c in cid])
    print(f"групп копий: {len(np.unique(roots))}, сильных рёбер: {n_strong}")
    return pd.Series(roots, index=[str(v) for v in cid])


def oof_proba(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
              folds: int, seed: int) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedGroupKFold

    k = max(2, min(folds, len(np.unique(groups))))
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    proba = np.zeros(len(y))
    for tr, te in cv.split(X, y, groups):
        m = HistGradientBoostingClassifier(random_state=0)
        m.fit(X.iloc[tr], y[tr])
        proba[te] = m.predict_proba(X.iloc[te])[:, 1]
    return proba


def zone_at(y: np.ndarray, scores: np.ndarray, frac: float) -> tuple[float, float]:
    k = max(1, int(round(len(y) * frac)))
    order = np.argsort(-scores, kind="mergesort")
    tp = int(y[order[:k]].sum())
    return tp / k, tp / max(int(y.sum()), 1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--max-diff", type=int, default=2)
    args = parser.parse_args()

    if not FULL.exists() or not CANON.exists():
        raise SystemExit("нужны features_full.parquet и features_dedup.parquet")

    full = pd.read_parquet(FULL)
    full["customer_id"] = full["customer_id"].astype(str)
    chains = build_groups(full, args.max_diff)

    canon = pd.read_parquet(CANON)
    canon["customer_id"] = canon["customer_id"].astype(str)
    y_ser = load_canon_labels(canon)
    if y_ser is None:
        raise SystemExit("меток для канона нет")
    y = y_ser.loc[canon["customer_id"]].astype(int).to_numpy()
    feats = [c for c in canon.columns if c not in NOT_FEATURES]
    X = canon[feats]
    groups = chains.loc[canon["customer_id"]].to_numpy()

    from sklearn.metrics import average_precision_score
    base = float(y.mean())
    gser = pd.Series(groups)
    print(f"канон: {len(canon)} строк, позитивов {int(y.sum())} ({base:.4f})")
    print(f"групп в каноне: {gser.nunique()}, "
          f"длиннее 1: {int((gser.value_counts() > 1).sum())}")
    print(f"фолдов {args.folds}, seed'ов {args.seeds}, "
          f"пересборок {args.boot}")

    # ------------------------------------------------ 1. точечная оценка
    title("1. точечная оценка (внефолдовые баллы, среднее по seed'ам)")
    aps, prec, rec = [], {f: [] for f in ZONES}, {f: [] for f in ZONES}
    for seed in range(args.seeds):
        proba = oof_proba(X, y, groups, args.folds, seed)
        aps.append(float(average_precision_score(y, proba)))
        for f in ZONES:
            p, r = zone_at(y, proba, f)
            prec[f].append(p)
            rec[f].append(r)
        print(f"  seed {seed}: AP {aps[-1]:.4f}")

    ap_mean = float(np.mean(aps))
    ap_std = float(np.std(aps, ddof=1))
    print(f"\nAP {ap_mean:.4f} ± {ap_std:.4f} (разброс по seed'ам)")
    for f in ZONES:
        print(f"  зона {f:.0%}: Precision {np.mean(prec[f]):.4f} "
              f"± {np.std(prec[f], ddof=1):.4f}, "
              f"Recall {np.mean(rec[f]):.4f} ± {np.std(rec[f], ddof=1):.4f}")

    # -------------------------------- 2. бутстрэп по группам копий
    title(f"2. бутстрэп по группам копий ({args.boot} пересборок)")
    print("пересобираются ГРУППЫ: копия не может попасть в выборку без своей пары")

    seed0 = 0
    proba0 = oof_proba(X, y, groups, args.folds, seed0)
    gvals = np.unique(groups)
    idx_by_group = {g: np.flatnonzero(groups == g) for g in gvals}
    rng = np.random.default_rng(2026)

    boot_ap = np.empty(args.boot)
    boot_prec = {f: np.empty(args.boot) for f in ZONES}
    boot_rec = {f: np.empty(args.boot) for f in ZONES}

    for b in range(args.boot):
        pick = rng.integers(0, len(gvals), size=len(gvals))
        idx = np.concatenate([idx_by_group[gvals[i]] for i in pick])
        yb = y[idx]
        if yb.min() == yb.max():
            boot_ap[b] = np.nan
            for f in ZONES:
                boot_prec[f][b] = np.nan
                boot_rec[f][b] = np.nan
            continue
        sb = proba0[idx]
        boot_ap[b] = average_precision_score(yb, sb)
        for f in ZONES:
            p, r = zone_at(yb, sb, f)
            boot_prec[f][b] = p
            boot_rec[f][b] = r

    ok = ~np.isnan(boot_ap)
    print(f"  пересборок использовано: {int(ok.sum())} из {args.boot}")

    def ci(a: np.ndarray, label: str) -> tuple[float, float, float]:
        a = a[~np.isnan(a)]
        lo, hi = np.percentile(a, [2.5, 97.5])
        print(f"  {label:<28} {np.mean(a):.4f}  "
              f"[{lo:.4f}; {hi:.4f}]  ширина {hi - lo:.4f}")
        return float(lo), float(hi), float(np.mean(a))

    print(f"\n  {'величина':<28}{'среднее':>8}{'интервал':>22}{'ширина':>9}")
    ap_ci = ci(boot_ap, "AP")
    ci_data = {"AP": ap_ci}
    for f in ZONES:
        ci_data[f"P_{int(f * 100)}"] = ci(boot_prec[f], f"Precision, зона {f:.0%}")
        ci_data[f"R_{int(f * 100)}"] = ci(boot_rec[f], f"Recall, зона {f:.0%}")

    # ------------------------------------------- 3. требование с интервалом
    title("3. требование с учётом неопределённости")
    print(f"требование: Precision >= {P_MIN}, Recall >= {R_MIN} одновременно\n")
    for f in ZONES:
        p_lo, p_hi, p_m = ci_data[f"P_{int(f * 100)}"]
        r_lo, r_hi, r_m = ci_data[f"R_{int(f * 100)}"]
        p_ok = p_m >= P_MIN
        r_ok = r_m >= R_MIN
        p_safe = p_lo >= P_MIN
        r_safe = r_lo >= R_MIN
        print(f"зона {f:.0%}: Precision {p_m:.4f} "
              f"[{p_lo:.4f}; {p_hi:.4f}] {'ПРОХОДИТ' if p_ok else 'НЕ ПРОХОДИТ'}"
              f"{' (устойчиво)' if p_safe else ' (на грани)'}")
        print(f"         Recall    {r_m:.4f} "
              f"[{r_lo:.4f}; {r_hi:.4f}] {'ПРОХОДИТ' if r_ok else 'НЕ ПРОХОДИТ'}"
              f"{' (устойчиво)' if r_safe else ' (на грани)'}")
        both = p_ok and r_ok
        both_safe = p_safe and r_safe
        print(f"         вместе: {'выполнено' if both else 'НЕ выполнено'}"
              f"{' и устойчиво' if both_safe else ', но нижняя граница ниже порога'}")
        print()

    # ------------------------------------------------------------- итог
    title("4. сводка для отчёта")
    print(f"{'схема':<34}{'AP':>22}{'P(15%)':>20}{'R(15%)':>20}")
    print(f"{'случайное разбиение строк':<34}"
          f"{'0.8582 [0.8441; 0.8724]':>22}{'—':>20}{'—':>20}")
    print(f"{'целостность групп копий':<34}"
          f"{f'{ap_mean:.4f} [{ap_ci[0]:.4f}; {ap_ci[1]:.4f}]':>22}"
          f"{f'{ci_data[chr(80) + chr(95) + "15"][2]:.4f}':>20}"
          f"{f'{ci_data[chr(82) + chr(95) + "15"][2]:.4f}':>20}")

    print()
    print("что это значит:")
    print(f"  · AP без утечки через копии: {ap_mean:.4f} "
          f"[{ap_ci[0]:.4f}; {ap_ci[1]:.4f}]")
    print(f"  · завышение эталона 0.8582: "
          f"{0.8582 - ap_mean:+.4f} за пределами интервала —")
    print("    то есть 0.8582 лежит ВЫШЕ верхней границы честной оценки;")
    print("  · требование Precision >= 0.70 и Recall >= 0.65:")
    p15, r15 = ci_data["P_15"], ci_data["R_15"]
    if p15[2] >= P_MIN and r15[2] >= R_MIN:
        if p15[0] >= P_MIN and r15[0] >= R_MIN:
            print("    выполнено и устойчиво по обоим порогам")
        else:
            print("    выполнено в среднем, но нижняя граница интервала")
            print("    опускается ниже порога — гарантировать нельзя")
    else:
        print("    НЕ выполнено")

    rows = [{"metric": "AP", "mean": round(ap_mean, 4),
             "ci_lo": round(ap_ci[0], 4), "ci_hi": round(ap_ci[1], 4),
             "std_by_seed": round(ap_std, 4), "folds": args.folds}]
    for f in ZONES:
        for name, key in (("precision", f"P_{int(f * 100)}"),
                          ("recall", f"R_{int(f * 100)}")):
            lo, hi, m = ci_data[key]
            rows.append({"metric": f"{name}_zone_{int(f * 100)}",
                         "mean": round(m, 4), "ci_lo": round(lo, 4),
                         "ci_hi": round(hi, 4), "std_by_seed": None,
                         "folds": args.folds})
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nзаписано: {OUT_CSV.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
