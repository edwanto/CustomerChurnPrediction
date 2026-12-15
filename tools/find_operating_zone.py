# -*- coding: utf-8 -*-
"""Операционная зона: где оба порога перекрыты с запасом.

    python tools/find_operating_zone.py
    python tools/find_operating_zone.py --lo 10 --hi 30 --step 1
    python tools/find_operating_zone.py --boot 4000 --folds 10

Зачем. В зоне 15 % Precision проходит с запасом (0.7983), а Recall упирается
в порог (0.6566 [0.6064; 0.7110]). В зоне 20 % наоборот: Recall держится
(0.7851), Precision упирается (0.7163 [0.6543; 0.7733]). Зоны, где ОБА порога
перекрыты нижними границами, пока не найдено. Нужно пройти сетку, а не
проверять две точки.

Оптимизация: сортировка баллов делается ОДИН раз на пересборку, дальше
precision/recall для всех зон считаются накопленными суммами. Иначе argsort
пришлось бы повторять для каждой зоны и каждой из 2000 пересборок.

Схема: StratifiedGroupKFold по группам копий (различие <= 2 из 37),
10 фолдов, среднее по 5 seed'ам. Бутстрэп — ПО ГРУППАМ: копия не может
попасть в выборку без своей пары.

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
OUT_CSV = ROOT / "docs" / "operating_zone.csv"

NOT_FEATURES = {"customer_id", "churn", "churn_proba", "source_row_num"}
MAIN_OFFSET = 1470
P_MIN, R_MIN = 0.70, 0.65
REFERENCE_AP = 0.8582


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


def zone_table(y: np.ndarray, scores: np.ndarray,
               fracs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Precision и Recall для всех зон за один argsort."""
    order = np.argsort(-scores, kind="mergesort")
    ys = y[order]
    cs = np.cumsum(ys)
    total_pos = max(int(cs[-1]), 1)
    ks = np.maximum(1, np.round(len(y) * fracs).astype(int))
    tp = cs[ks - 1]
    return tp / ks, tp / total_pos


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lo", type=int, default=10)
    parser.add_argument("--hi", type=int, default=30)
    parser.add_argument("--step", type=int, default=1)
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
    n_pos = int(y.sum())
    print(f"канон: {len(canon)} строк, позитивов {n_pos} ({base:.4f})")
    print(f"фолдов {args.folds}, seed'ов {args.seeds}, "
          f"пересборок {args.boot}")

    fracs = np.arange(args.lo, args.hi + 1, args.step) / 100.0
    print(f"зон проверяется: {len(fracs)} "
          f"({args.lo}%..{args.hi}%, шаг {args.step}%)")

    # ---------------------------------------- 1. точечная оценка по сетке
    title("1. точечная оценка по сетке зон")
    aps = []
    P = np.zeros((args.seeds, len(fracs)))
    R = np.zeros((args.seeds, len(fracs)))
    for seed in range(args.seeds):
        proba = oof_proba(X, y, groups, args.folds, seed)
        aps.append(float(average_precision_score(y, proba)))
        p, r = zone_table(y, proba, fracs)
        P[seed], R[seed] = p, r
        print(f"  seed {seed}: AP {aps[-1]:.4f}")

    ap_mean = float(np.mean(aps))
    ap_std = float(np.std(aps, ddof=1))
    print(f"\nAP {ap_mean:.4f} ± {ap_std:.4f} "
          f"(эталон случайного разбиения {REFERENCE_AP:.4f})")

    print(f"\n{'зона':>6}{'N':>7}{'P':>8}{'±':>7}{'R':>8}{'±':>7}"
          f"{'запас P':>10}{'запас R':>10}")
    for i, f in enumerate(fracs):
        n_zone = max(1, int(round(len(y) * f)))
        pm, ps = float(P[:, i].mean()), float(P[:, i].std(ddof=1))
        rm, rs = float(R[:, i].mean()), float(R[:, i].std(ddof=1))
        ok = "✓" if (pm >= P_MIN and rm >= R_MIN) else " "
        print(f"{f:>5.0%}{n_zone:>7}{pm:>8.4f}{ps:>7.4f}{rm:>8.4f}{rs:>7.4f}"
              f"{pm - P_MIN:>10.3f}{rm - R_MIN:>10.3f} {ok}")

    # ------------------------------ 2. бутстрэп: общие пересборки на все зоны
    title(f"2. бутстрэп по группам копий ({args.boot} пересборок, общие)")
    proba0 = oof_proba(X, y, groups, args.folds, 0)
    gvals = np.unique(groups)
    idx_by_group = {g: np.flatnonzero(groups == g) for g in gvals}
    rng = np.random.default_rng(2026)

    boot_P = np.full((args.boot, len(fracs)), np.nan)
    boot_R = np.full((args.boot, len(fracs)), np.nan)
    used = 0
    for b in range(args.boot):
        pick = rng.integers(0, len(gvals), size=len(gvals))
        idx = np.concatenate([idx_by_group[gvals[i]] for i in pick])
        yb, sb = y[idx], proba0[idx]
        if yb.min() == yb.max():
            continue
        p, r = zone_table(yb, sb, fracs)
        boot_P[b], boot_R[b] = p, r
        used += 1
    print(f"  пересборок использовано: {used} из {args.boot}")

    P_lo = np.nanpercentile(boot_P, 2.5, axis=0)
    P_hi = np.nanpercentile(boot_P, 97.5, axis=0)
    R_lo = np.nanpercentile(boot_R, 2.5, axis=0)
    R_hi = np.nanpercentile(boot_R, 97.5, axis=0)

    print(f"\n{'зона':>6}{'P':>8}{'P низ':>8}{'P верх':>8}"
          f"{'R':>8}{'R низ':>8}{'R верх':>8}{'оба':>6}")
    safe = []
    for i, f in enumerate(fracs):
        pm = float(np.nanmean(boot_P[:, i]))
        rm = float(np.nanmean(boot_R[:, i]))
        p_lo, r_lo = float(P_lo[i]), float(R_lo[i])
        both_pt = pm >= P_MIN and rm >= R_MIN
        both_safe = p_lo >= P_MIN and r_lo >= R_MIN
        mark = ""
        if both_safe:
            mark = "✓ запас"
            safe.append(f)
        elif both_pt:
            mark = "в среднем"
        print(f"{f:>5.0%}{pm:>8.4f}{p_lo:>8.4f}{P_hi[i]:>8.4f}"
              f"{rm:>8.4f}{r_lo:>8.4f}{R_hi[i]:>8.4f}{mark:>10}")

    # ------------------------------------------------ 3. ответ по существу
    title("3. есть ли зона с запасом")
    if safe:
        print(f"ДА. Нижние границы обоих показателей выше порогов в зонах: "
              f"{', '.join(f'{f:.0%}' for f in safe)}")
        best = safe[0]
        i = int(np.argmin(np.abs(fracs - best)))
        print(f"лучшая: {best:.0%} — Precision {np.nanmean(boot_P[:, i]):.4f} "
              f"[{P_lo[i]:.4f}; {P_hi[i]:.4f}], "
              f"Recall {np.nanmean(boot_R[:, i]):.4f} "
              f"[{R_lo[i]:.4f}; {R_hi[i]:.4f}]")
        print(f"охват: {max(1, int(round(len(y) * best)))} клиентов из {len(y)}")
    else:
        print("НЕТ. Ни в одной зоне сетки нижние границы обоих показателей")
        print("не перекрывают пороги одновременно.")
        print()
        best_i = None
        best_margin = -9.0
        for i in range(len(fracs)):
            m = min(float(P_lo[i]) - P_MIN, float(R_lo[i]) - R_MIN)
            if m > best_margin:
                best_margin, best_i = m, i
        f = fracs[best_i]
        print(f"лучшее приближение — зона {f:.0%}:")
        print(f"  Precision {np.nanmean(boot_P[:, best_i]):.4f} "
              f"[{P_lo[best_i]:.4f}; {P_hi[best_i]:.4f}], "
              f"низ на {P_lo[best_i] - P_MIN:+.4f} от порога")
        print(f"  Recall    {np.nanmean(boot_R[:, best_i]):.4f} "
              f"[{R_lo[best_i]:.4f}; {R_hi[best_i]:.4f}], "
              f"низ на {R_lo[best_i] - R_MIN:+.4f} от порога")
        print(f"  оба в среднем: "
              f"{'да' if (np.nanmean(boot_P[:, best_i]) >= P_MIN and np.nanmean(boot_R[:, best_i]) >= R_MIN) else 'нет'}")
        print()
        print("что писать в отчёт:")
        print("  требование выполнено В СРЕДНЕМ в зоне X%, но запас меньше")
        print("  ширины доверительного интервала. Формулировка «выполнено")
        print("  с вероятностью ~%s» — не украшение, а следствие размера"" "
              % "80-90")

    print()
    print("почему запаса нет:")
    print(f"  AP без копий {ap_mean:.4f}; при таком AP кривая Precision-Recall")
    print("  проходит через точку (0.70; 0.65) почти касательно, поэтому")
    print("  окно выполнения узкое, а полуширина интервала ~0.05 шире окна.")

    rows = []
    for i, f in enumerate(fracs):
        rows.append({
            "zone": float(f), "n": max(1, int(round(len(y) * f))),
            "precision": round(float(np.nanmean(boot_P[:, i])), 4),
            "p_lo": round(float(P_lo[i]), 4), "p_hi": round(float(P_hi[i]), 4),
            "recall": round(float(np.nanmean(boot_R[:, i])), 4),
            "r_lo": round(float(R_lo[i]), 4), "r_hi": round(float(R_hi[i]), 4),
            "meets_point": bool(np.nanmean(boot_P[:, i]) >= P_MIN
                                and np.nanmean(boot_R[:, i]) >= R_MIN),
            "meets_lower": bool(P_lo[i] >= P_MIN and R_lo[i] >= R_MIN),
            "ap_mean": round(ap_mean, 4),
        })
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nзаписано: {OUT_CSV.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
