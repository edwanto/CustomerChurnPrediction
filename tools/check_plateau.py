# -*- coding: utf-8 -*-
"""Плато в баллах и сравнение изотонной калибровки с Платтом.

    python tools/check_plateau.py                 # сухой прогон, 3 повтора
    python tools/check_plateau.py --repeats 1     # быстрее, числа сдвинутся
    python tools/check_plateau.py --csv           # записать docs/plateau.csv

ЗАЧЕМ
-----
check_deployed показал, что артефакт с ensemble=False даёт 24 уникальных
балла на 2006 профилей: плато до 762 клиентов (38 %). Причина не в модели,
а в упаковке вероятности: изотонная регрессия — ступенчатая функция,
она склеивает соседние сырые баллы в один выход.

Следствие для задачи. Решение принимает отдел удержания: он берёт верхушку
списка. Если 339 клиентов имеют одинаковый балл, порядок внутри них
произволен, и приоритизация внутри плато невозможна — а приоритизация
и есть цель модели.

Этот скрипт отвечает на три вопроса.

1. Есть ли плато в ТЕКУЩЕМ scores.parquet. Там вектор усреднён по трём
   повторам, каждый со своей изотонной картой; усреднение разных
   ступенчатых функций даёт более мелкую сетку, но не устраняет ступени.
   Проверяется без обучения, по готовому файлу.

2. Сколько плато даёт Платт (method='sigmoid'). Он строго монотонен:
   каждому уникальному сырому баллу соответствует свой выход, плато
   невозможно по построению.

3. Что меняется в решениях, если перейти на Платт. Сравнение идёт по
   составу списка контактов (верхние k клиентов), а не по порогам:
   у двух калибровок разная шкала, и сравнение «при 0.4613» было бы
   сравнением разных вещей.

ЧЕГО СКРИПТ НЕ ДЕЛАЕТ
---------------------
Не пишет артефакт, не трогает scores.parquet, quality.json и thresholds.csv.
С --csv пишет только docs/plateau.csv.

Платт реализован логистической регрессией на сыром балле:
p = sigmoid(a * x + b). Это формула Платта 1999 года. sklearn в
CalibratedClassifierCV добавляет к целевой переменной сглаживание
(smoothing) против переобучения на малых выборках; здесь оно не нужно
(2006 профилей), но из-за него числа могут отличаться от
CalibratedClassifierCV(method='sigmoid') в третьем знаке.

Сырые баллы у обеих калибровок одни и те же: проверяется, что уникальность
теряется именно на калибровке, а не в модели.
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

try:
    from src.procedure import DEFAULT_PARAMS, group_splits, hgb
except ModuleNotFoundError:
    raise SystemExit(
        "не найден src/procedure.py. Проверьте: Test-Path src\\procedure.py"
    )

PROC = ROOT / "data" / "processed"
DOCS = ROOT / "docs"
CANON = PROC / "features_dedup.parquet"
FULL = PROC / "features_full.parquet"
SCORES = PROC / "scores.parquet"
QJSON = PROC / "quality.json"
FEATS_JSON = ROOT / "models" / "feats.json"
PARAMS_JSON = DOCS / "model_params_hgb.json"
OUT_CSV = DOCS / "plateau.csv"

MAIN_OFFSET = 1470
MAX_DIFF = 2
ZONE_TARGET = 0.17


def title(t: str) -> None:
    print("\n" + t)
    print("=" * len(t))


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def find(self, x: int) -> int:
        self.parent.setdefault(x, x)
        r = x
        while self.parent[r] != r:
            r = self.parent[r]
        while self.parent[x] != r:
            self.parent[x], x = r, self.parent[x]
        return r

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def copy_groups(full: pd.DataFrame, feats: list[str], max_diff: int) -> dict:
    cid = (pd.to_numeric(full["customer_id"], errors="raise")
             .astype(int).to_numpy())
    pos = {int(c): i for i, c in enumerate(cid)}
    Xs = full[feats].astype(str).to_numpy()
    uf = UnionFind()
    for c in pos:
        uf.find(c)
    for c, i in pos.items():
        j = pos.get(c + MAIN_OFFSET)
        if j is None:
            continue
        if int((Xs[i] != Xs[j]).sum()) <= max_diff:
            uf.union(int(cid[i]), int(cid[j]))
    roots = {int(c): uf.find(int(c)) for c in cid}
    print(f"цепочки копий: {len(set(roots.values()))} групп на {len(roots)} строк")
    return roots


def label_map(canon: pd.DataFrame) -> dict:
    if "churn" in canon.columns:
        ids = (pd.to_numeric(canon["customer_id"], errors="raise")
                 .astype(int).to_numpy())
        y = canon["churn"].astype(int).to_numpy()
        return dict(zip(ids.tolist(), y.tolist()))
    for path in sorted((ROOT / "data" / "raw").glob("*.xlsx")):
        try:
            sheets = pd.ExcelFile(path).sheet_names
        except Exception:  # noqa: BLE001
            continue
        sheet = next((s for s in sheets if "comm" in s.lower()), None)
        if sheet is None:
            continue
        src = pd.read_excel(path, sheet_name=sheet)
        ci = next((c for c in src.columns if str(c).lower() == "customerid"), None)
        cy = next((c for c in src.columns if str(c).lower() == "churn"), None)
        if ci is None or cy is None:
            continue
        src = src[[ci, cy]].rename(columns={ci: "cid", cy: "y"}).dropna()
        src = src.assign(cid=pd.to_numeric(src["cid"], errors="raise").astype(int))
        src = src.drop_duplicates("cid", keep="first")
        return dict(zip(src["cid"].tolist(), src["y"].astype(int).tolist()))
    return {}


def make_calibrator(method: str):
    """Обёртка с единым интерфейсом fit / predict(вероятность)."""
    if method == "isotonic":
        from sklearn.isotonic import IsotonicRegression
        return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    if method == "sigmoid":
        from sklearn.linear_model import LogisticRegression

        class Platt:
            """p = sigmoid(a * x + b). Строго монотонен: плато невозможно."""

            def __init__(self) -> None:
                self.lr = LogisticRegression(C=1e4, max_iter=1000,
                                            solver="lbfgs")

            def fit(self, x, y):
                self.lr.fit(np.asarray(x, float).reshape(-1, 1), y)
                return self

            def predict(self, x):
                return self.lr.predict_proba(
                    np.asarray(x, float).reshape(-1, 1))[:, 1]

        return Platt()

    raise SystemExit(f"неизвестный метод калибровки: {method}")


def oof_vector(method: str, X, y, groups, params, folds, repeats, inner):
    """Внефолдовый вектор: сырой и калиброванный данным методом."""
    n = len(y)
    mat_raw = np.zeros((repeats, n))
    mat_cal = np.zeros((repeats, n))

    for r in range(repeats):
        seed = 42 + r
        splits = group_splits(X, y, groups, folds, seed)
        col_raw = np.zeros(n)
        col_cal = np.zeros(n)

        for tr, te in splits:
            inner_splits = group_splits(X.iloc[tr], y[tr], groups[tr],
                                        inner, seed)
            raw_in = np.zeros(len(tr))
            for itr, ite in inner_splits:
                m = hgb(params)
                m.fit(X.iloc[tr].iloc[itr], y[tr][itr])
                raw_in[ite] = m.predict_proba(
                    X.iloc[tr].iloc[ite])[:, 1]

            cal = make_calibrator(method)
            cal.fit(raw_in, y[tr])

            final = hgb(params)
            final.fit(X.iloc[tr], y[tr])
            p_te = final.predict_proba(X.iloc[te])[:, 1]

            col_raw[te] = p_te
            col_cal[te] = cal.predict(p_te)

        mat_raw[r] = col_raw
        mat_cal[r] = col_cal
        print(f"  повтор {r}: готово")

    return mat_raw.mean(axis=0), mat_cal.mean(axis=0)


def plateau(name: str, s: np.ndarray) -> dict:
    r = pd.Series(np.round(np.asarray(s, float), 9))
    vc = r.value_counts()
    biggest = int(vc.iloc[0]) if len(vc) else 0
    print(f"{name:<26} n={len(r):>5}  уникальных={r.nunique():>5}  "
          f"макс плато={biggest:>4} ({biggest / len(r):.1%})")
    return {"name": name, "n": int(len(r)), "unique": int(r.nunique()),
            "max_plateau": biggest,
            "max_plateau_share": float(biggest / len(r)),
            "median_plateau": float(vc.median()) if len(vc) else 0.0,
            "vector": r.to_numpy()}


def boundary(name: str, s: np.ndarray, k: int) -> dict:
    """Что происходит на границе списка из k клиентов.

    Порог = минимальный балл среди отмеченных. Если этот балл делят много
    клиентов, то «ровно k» недостижимо: все они попадают в список или
    никто, и выбор между ними произволен.
    """
    order = np.argsort(-np.asarray(s, float), kind="mergesort")
    thr = float(s[order[:k]].min())
    n_eq = int((np.asarray(s) == thr).sum())
    n_ge = int((np.asarray(s) >= thr).sum())
    print(f"{name:<26} k={k:>4}  порог={thr:.6f}  "
          f"с этим баллом={n_eq:>4}  попадает всего={n_ge:>4}")
    return {"name": name, "k": k, "threshold": thr,
            "n_equal": n_eq, "n_ge": n_ge}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--inner", type=int, default=3)
    ap.add_argument("--csv", action="store_true",
                    help="записать docs/plateau.csv")
    a = ap.parse_args()

    from sklearn.metrics import (average_precision_score, brier_score_loss)
    from scipy.stats import spearmanr

    # ------------------------------------------------------------ блок 0
    title("блок 0. база")
    canon = pd.read_parquet(CANON)
    canon = canon.assign(
        customer_id=pd.to_numeric(canon["customer_id"], errors="raise").astype(int))
    cid = canon["customer_id"].to_numpy()

    feats = json.loads(FEATS_JSON.read_text(encoding="utf-8"))
    X = canon[feats].reset_index(drop=True)
    y = np.array([label_map(canon)[int(c)] for c in cid], dtype=int)

    full = pd.read_parquet(FULL)
    full = full.assign(
        customer_id=pd.to_numeric(full["customer_id"], errors="raise").astype(int))
    roots = copy_groups(full, feats, MAX_DIFF)
    groups = np.array([roots[int(c)] for c in cid], dtype=np.int64)

    params = dict(DEFAULT_PARAMS)
    if PARAMS_JSON.exists():
        params.update(json.loads(PARAMS_JSON.read_text(encoding="utf-8")))

    print(f"база {len(X)}, уходов {int(y.sum())}, преваленс {y.mean():.6f}")
    print(f"признаков {len(feats)}, групп копий {len(np.unique(groups))}")
    print(f"параметры: {params}")
    print(f"повторов {a.repeats}, фолдов {a.folds}, внутренних {a.inner}")

    k17 = max(1, int(round(len(y) * ZONE_TARGET)))

    # ------------------------------------------- блок 1: готовый файл
    title("блок 1. плато в текущем scores.parquet")
    sc = pd.read_parquet(SCORES)
    sc = sc.assign(
        customer_id=pd.to_numeric(sc["customer_id"], errors="raise").astype(int))
    m = sc[["customer_id", "churn_proba"]].set_index("customer_id")
    s_file = m.loc[cid, "churn_proba"].to_numpy()

    q = json.loads(QJSON.read_text(encoding="utf-8")) if QJSON.exists() else {}
    plat_file = plateau("scores.parquet", s_file)
    print(f"AP этого вектора {average_precision_score(y, s_file):.4f} "
          f"(в quality.json {q.get('ap_калиброванного', '—')})")

    print("\nграницы стандартных порогов из quality.json:")
    known = []
    for label, thr in [
        ("high (10 %)", (q.get("пороги") or {}).get("high")),
        ("зона 17 %", (q.get("зона_17") or {}).get("порог")),
        ("1/3 сервиса", q.get("порог_сервиса_1_3")),
        ("medium (30 %)", (q.get("пороги") or {}).get("medium")),
    ]:
        if thr is None:
            continue
        n_eq = int((np.abs(s_file - float(thr)) < 1e-12).sum())
        print(f"  {label:<16} {float(thr):.6f}  клиентов ровно с этим "
              f"баллом: {n_eq}")
        known.append({"порог": label, "значение": float(thr), "n_equal": n_eq})

    print("\nграница списка:")
    b_file = boundary("scores.parquet", s_file, k17)

    # ------------------------------------ блок 2: изотонная, пересчёт
    title("блок 2. внефолдовый вектор, изотонная калибровка")
    raw_iso, s_iso = oof_vector("isotonic", X, y, groups, params,
                                a.folds, a.repeats, a.inner)
    plat_raw_iso = plateau("сырой HGB", raw_iso)
    plat_iso = plateau("изотонная", s_iso)
    print(f"AP {average_precision_score(y, s_iso):.4f}  "
          f"Brier {brier_score_loss(y, s_iso):.4f}  "
          f"(сверка с quality.json: {q.get('ap_калиброванного', '—')})")
    b_iso = boundary("изотонная", s_iso, k17)

    # ----------------------------------------- блок 3: Платт
    title("блок 3. внефолдовый вектор, Платт")
    raw_sig, s_sig = oof_vector("sigmoid", X, y, groups, params,
                                a.folds, a.repeats, a.inner)
    plat_raw_sig = plateau("сырой HGB", raw_sig)
    plat_sig = plateau("Платт", s_sig)
    print(f"AP {average_precision_score(y, s_sig):.4f}  "
          f"Brier {brier_score_loss(y, s_sig):.4f}")
    b_sig = boundary("Платт", s_sig, k17)

    print("\nсырые баллы у обеих калибровок одни и те же по построению: "
          "если они полны, а выход ступенчатый — виновата калибровка")
    print(f"  совпадение сырых векторов: "
          f"{'да' if np.allclose(raw_iso, raw_sig) else 'нет'}")

    # ---------------------------------------- блок 4: сравнение
    title("блок 4. что меняется при переходе на Платт")

    def top_set(s, k):
        return set(np.argsort(-s, kind="mergesort")[:k])

    top_iso = top_set(s_iso, k17)
    top_sig = top_set(s_sig, k17)
    only_iso = len(top_iso - top_sig)
    only_sig = len(top_sig - top_iso)
    print(f"верхние {k17} клиентов: перестановок {only_iso} из {k17} "
          f"({only_iso / k17:.1%})")
    print(f"Спирмен изотонная ↔ Платт {spearmanr(s_iso, s_sig).correlation:.6f}")
    print(f"Спирмен изотонная ↔ файл  {spearmanr(s_iso, s_file).correlation:.6f}")
    print(f"Спирмен Платт ↔ файл       {spearmanr(s_sig, s_file).correlation:.6f}")

    base = float(y.mean())
    print(f"\n{'вектор':<22}{'AP':>8}{'Brier':>9}{'уник.':>8}"
          f"{'P 17%':>9}{'R 17%':>9}{'lift':>7}")
    rows = []
    for nm, vec, k, thr_ in (("файл", s_file, b_file["k"], b_file["threshold"]),
                             ("изотонная", s_iso, b_iso["k"], b_iso["threshold"]),
                             ("Платт", s_sig, b_sig["k"], b_sig["threshold"])):
        order = np.argsort(-vec, kind="mergesort")[:k]
        tp = int(y[order].sum())
        prec = tp / k
        rec = tp / max(int(y.sum()), 1)
        apv = average_precision_score(y, vec)
        brv = brier_score_loss(y, vec)
        uniq = int(len(np.unique(np.round(vec, 9))))
        print(f"{nm:<22}{apv:>8.4f}{brv:>9.4f}{uniq:>8}"
              f"{prec:>9.4f}{rec:>9.4f}{prec / base:>7.2f}")
        rows.append({"вектор": nm, "ap": round(float(apv), 6),
                     "brier": round(float(brv), 6), "уникальных": uniq,
                     "k": k, "порог": round(float(thr_), 6),
                     "precision": round(prec, 6),
                     "recall": round(rec, 6),
                     "lift": round(prec / base, 3)})

    print("\nP и R в зоне 17 % считаны при пороге, который сама калибровка "
          "даёт на k = 341; сравнение описывает сдвиг, а не улучшение")

    # ------------------------------------------------------------ итог
    title("итог")
    print(f"плато в файле: {plat_file['unique']} уникальных значений, "
          f"максимум {plat_file['max_plateau']} клиентов "
          f"({plat_file['max_plateau_share']:.1%})")
    print(f"плато у изотонной: {plat_iso['unique']} уникальных, "
          f"максимум {plat_iso['max_plateau']}")
    print(f"плато у Платта:    {plat_sig['unique']} уникальных, "
          f"максимум {plat_sig['max_plateau']}")
    print(f"на границе списка из {k17} клиентов: изотонная склеивает "
          f"{b_iso['n_equal']}, Платт — {b_sig['n_equal']}")
    print(f"Brier: изотонная {rows[1]['brier']:.4f}, "
          f"Платт {rows[2]['brier']:.4f}")

    if a.csv:
        df = pd.DataFrame(rows)
        df.insert(0, "источник", "check_plateau")
        df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
        print(f"\nзаписано: {OUT_CSV.relative_to(ROOT)}")
    else:
        print("\nсухой прогон по калибровкам. файл не записан (--csv)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
