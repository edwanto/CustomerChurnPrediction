# -*- coding: utf-8 -*-
"""Требования Precision/Recall при честной схеме (без копий в обучении).

    python tools/check_requirements_grouped.py
    python tools/check_requirements_grouped.py --folds 5 10 --seeds 5

Зачем. requirements.md требует Precision >= 0.70 и Recall >= 0.65
одновременно. В docs/thresholds.csv требование выполнено в зоне 20 %:
Precision 0.7606, Recall 0.8311. Но эти числа получены на внефолдовых
баллах при СЛУЧАЙНОМ разбиении строк, а в данных 1467 пар почти-копий
(различие <= 2 из 37 признаков). При запрете копиям попадать в оба фолда
AP падает с 0.8585 до 0.78-0.80. Значит и Precision в рабочей зоне
мог упасть ниже требования.

Что делает скрипт:
  1. строит группы копий по сильным рёбрам (различие <= --max-diff);
  2. считает внефолдовые баллы при целостности групп:
     StratifiedGroupKFold, несколько seed'ов — чтобы получить разброс,
     а не одно число (GroupKFold детерминирован, seed'ы бесполезны);
  3. для зон 5/10/20/30/50 % считает Precision, Recall и lift;
  4. ищет, существует ли зона, где выполнены ОБА требования;
  5. сравнивает с docs/thresholds.csv.

Зоны считаются по РАНГУ балла (топ-N% клиентов), а не по абсолютному
порогу: баллы HGB без изотонной калибровки, и сравнивать их с 0.3623
из thresholds.csv нельзя — там калиброванный артефакт.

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
THRESH = ROOT / "docs" / "thresholds.csv"
OUT_CSV = ROOT / "docs" / "requirements_grouped.csv"

NOT_FEATURES = {"customer_id", "churn", "churn_proba", "source_row_num"}
MAIN_OFFSET = 1470
P_MIN = 0.70
R_MIN = 0.65
ZONES = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]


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


def build_groups(full: pd.DataFrame, max_diff: int) -> np.ndarray:
    """Группы копий: сильные рёбра по customer_id + offset, замыкание по ним."""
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
        d = int((Xstr[i] != Xstr[j]).sum())
        if d <= max_diff:
            uf.union(int(cid[i]), int(cid[j]))
            n_strong += 1
    roots = np.array([uf.find(int(c)) for c in cid])
    print(f"групп копий: {len(np.unique(roots))}, сильных рёбер: {n_strong}")
    return pd.Series(roots, index=[str(v) for v in cid])


def oof_scores(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
               folds: int, seed: int) -> np.ndarray:
    """Внефолдовые баллы при StratifiedGroupKFold с заданным seed."""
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


def zone_metrics(y: np.ndarray, scores: np.ndarray, frac: float) -> dict:
    """Топ-frac по баллу: precision, recall, lift."""
    n = len(y)
    k = max(1, int(round(n * frac)))
    order = np.argsort(-scores, kind="mergesort")
    top = order[:k]
    tp = int(y[top].sum())
    base = float(y.mean())
    prec = tp / k
    rec = tp / max(int(y.sum()), 1)
    return {"zone": frac, "n": k, "tp": tp,
            "precision": round(prec, 4), "recall": round(rec, 4),
            "lift": round(prec / base, 2) if base else float("nan")}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[5, 10])
    parser.add_argument("--seeds", type=int, default=5)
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

    base = float(y.mean())
    print(f"канон: {len(canon)} строк, позитивов {int(y.sum())} "
          f"({base:.4f})")
    sizes = pd.Series(groups).value_counts()
    print(f"групп: {len(sizes)}, длиннее 1: {int((sizes > 1).sum())}, "
          f"строк в них {int(sizes[sizes > 1].sum())} "
          f"({sizes[sizes > 1].sum() / len(canon):.1%})")
    print(f"требование: Precision >= {P_MIN}, Recall >= {R_MIN}")

    # ------------------------------------------------------- базовые зоны
    title("1. зоны при случайном разбиении строк (как в thresholds.csv)")
    from sklearn.model_selection import StratifiedKFold
    from sklearn.ensemble import HistGradientBoostingClassifier

    cv = StratifiedKFold(n_splits=15, shuffle=True, random_state=0)
    proba_s = np.zeros(len(y))
    for tr, te in cv.split(X, y):
        m = HistGradientBoostingClassifier(random_state=0)
        m.fit(X.iloc[tr], y[tr])
        proba_s[te] = m.predict_proba(X.iloc[te])[:, 1]

    print(f"{'зона':>7}{'N':>7}{'TP':>6}{'Precision':>11}{'Recall':>9}{'lift':>7}")
    base_rows = []
    for f in ZONES:
        r = zone_metrics(y, proba_s, f)
        base_rows.append({"scheme": "stratified", **r})
        print(f"{r['zone']:>6.0%}{r['n']:>7}{r['tp']:>6}"
              f"{r['precision']:>11.4f}{r['recall']:>9.4f}{r['lift']:>7.2f}")

    # ------------------------------------------------ групповая схема
    title(f"2. зоны при целостности групп копий "
          f"({len(args.folds)} режима × {args.seeds} seed'ов)")
    rows = []
    for k in args.folds:
        per_zone: dict[float, list[dict]] = {f: [] for f in ZONES}
        aps = []
        for seed in range(args.seeds):
            proba = oof_scores(X, y, groups, k, seed)
            from sklearn.metrics import average_precision_score
            aps.append(float(average_precision_score(y, proba)))
            for f in ZONES:
                per_zone[f].append(zone_metrics(y, proba, f))
        print(f"\nфолдов {k}: AP {np.mean(aps):.4f} "
              f"± {np.std(aps, ddof=1):.4f}")
        print(f"{'зона':>7}{'N':>7}{'TP':>6}{'Precision':>11}"
              f"{'±':>8}{'Recall':>9}{'±':>8}{'lift':>7}")
        for f in ZONES:
            z = per_zone[f]
            prec = np.array([r["precision"] for r in z])
            rec = np.array([r["recall"] for r in z])
            tp = int(np.mean([r["tp"] for r in z]))
            print(f"{f:>6.0%}{z[0]['n']:>7}{tp:>6}"
                  f"{prec.mean():>11.4f}{prec.std(ddof=1):>8.4f}"
                  f"{rec.mean():>9.4f}{rec.std(ddof=1):>8.4f}"
                  f"{z[0]['lift']:>7.2f}")
            rows.append({"scheme": f"grouped_{k}", "zone": f,
                         "n": z[0]["n"], "tp": tp,
                         "precision": round(float(prec.mean()), 4),
                         "precision_std": round(float(prec.std(ddof=1)), 4),
                         "recall": round(float(rec.mean()), 4),
                         "recall_std": round(float(rec.std(ddof=1)), 4),
                         "lift": round(float(np.mean([r["lift"] for r in z])), 2),
                         "ap_mean": round(float(np.mean(aps)), 4)})

    # -------------------------------------------- 3. выполнено ли требование
    title("3. выполнено ли требование")
    ok_any = False
    for scheme in sorted({r["scheme"] for r in rows}):
        sub = [r for r in rows if r["scheme"] == scheme]
        hits = [r for r in sub if r["precision"] >= P_MIN and r["recall"] >= R_MIN]
        if hits:
            ok_any = True
            best = max(hits, key=lambda r: r["precision"])
            print(f"{scheme}: ДА, зона {best['zone']:.0%} — "
                  f"Precision {best['precision']:.4f}, "
                  f"Recall {best['recall']:.4f} "
                  f"(lift {best['lift']})")
        else:
            # насколько не хватило
            closest = max(sub, key=lambda r: min(
                r["precision"] - P_MIN, r["recall"] - R_MIN))
            print(f"{scheme}: НЕТ ни одной зоны. Ближе всего зона "
                  f"{closest['zone']:.0%}: Precision {closest['precision']:.4f} "
                  f"({closest['precision'] - P_MIN:+.4f}), Recall "
                  f"{closest['recall']:.4f} ({closest['recall'] - R_MIN:+.4f})")

    # ---------------------------------------------- 4. сравнение с эталоном
    title("4. сравнение с docs/thresholds.csv")
    if THRESH.exists():
        th = pd.read_csv(THRESH, encoding="utf-8-sig")
        print("сохранённые зоны (случайное разбиение, калиброванный артефакт):")
        print(th.to_string(index=False))
        target = th[th.iloc[:, 0].astype(str).str.contains("20|0.2", na=False)]
        if len(target):
            row = target.iloc[0]
            print(f"\nзона 20 %: Precision "
                  f"{row.get('precision', 'н/д')}, Recall {row.get('recall', 'н/д')}")
    else:
        print(f"файла {THRESH.name} нет")

    print("\nпочему числа ниже:")
    print("  в thresholds.csv баллы изотонно калиброваны на OOF с утечкой;")
    print("  здесь — сырые вероятности HGB без калибровки и без копий")
    print("  в обучении. Абсолютные значения не сравнимы, зоны по рангу — да.")

    # ------------------------------------------------------------- итог
    title("5. итог")
    print(f"требование: Precision >= {P_MIN} и Recall >= {R_MIN} одновременно")
    print(f"при случайном разбиении: "
          f"{'выполнено' if any(r['precision'] >= P_MIN and r['recall'] >= R_MIN for r in base_rows) else 'не выполнено'}"
          f" (зона 20 %: "
          f"{next((r['precision'] for r in base_rows if r['zone'] == 0.20), float('nan')):.4f} / "
          f"{next((r['recall'] for r in base_rows if r['zone'] == 0.20), float('nan')):.4f})")
    print(f"при целостности групп копий: "
          f"{'выполнено' if ok_any else 'НЕ ВЫПОЛНЕНО'}")
    print()
    if ok_any:
        print("Требование держится и без копий в обучении.")
        print("В отчёт: зоны и Precision/Recall приводить с указанием схемы;")
        print("AP без копий 0.78-0.80, а 0.8582 — при случайном разбиении.")
    else:
        print("Требование Precision >= 0.70 при Recall >= 0.65 НЕ ДОСТИГАЕТСЯ")
        print("на честной схеме. Это надо признать, а не сглаживать.")
        print("Что можно сделать:")
        print("  · пересмотреть набор признаков (копии различимы лишь 1-2 полями);")
        print("  · проверить, не держится ли Precision на самих копиях;")
        print("  · переформулировать требования под реально достижимый уровень,")
        print("    объяснив, почему прежний уровень был завышен утечкой.")

    pd.DataFrame(base_rows + rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nзаписано: {OUT_CSV.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
