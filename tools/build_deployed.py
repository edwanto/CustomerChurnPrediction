# -*- coding: utf-8 -*-
"""Сравнение развёрнутого артефакта с новой процедурой. Сухой прогон.

    python tools/build_deployed.py             # сравнение, ничего не пишет
    python tools/build_deployed.py --save      # собрать новый артефакт
    python tools/build_deployed.py --save --nested models/hgb_final_old.joblib

ЧТО СРАВНИВАЕТСЯ
----------------
Старый артефакт models/hgb_final.joblib:
    CalibratedClassifierCV(cv=5, ensemble='auto', method='isotonic')
    → пять моделей, predict_proba возвращает их среднее;
    → калибровщики обучены на стратифицированных фолдах, о копиях не знают.

Новая процедура src/procedure.build_artifact:
    CalibratedClassifierCV(cv=<групповые сплиты>, ensemble=False)
    → одна модель на всех данных;
    → калибровщик обучен на внефолдовых баллах групповых фолдов;
    → процедура совпадает с той, что проверяется в CV (fit_for_evaluation).

Сравнение идёт на 2006 профилях канона, на одних и тех же признаках
в порядке models/feats.json.

ЧТО ПЕЧАТАЕТСЯ
--------------
1. Спирмен и максимальное расхождение баллов двух артефактов.
2. Сколько уникальных значений у каждого: изотонная калибровка даёт плато,
   внутри которого ранжирование произвольно. Для приоритизации это важно.
3. Brier обоих на 2006 профилях. Оба числа in-sample по отношению
   к своим обучающим данным, поэтому Brier старого занижен: он видел
   все 2006 строк пять раз. Это не сравнение качества, а проверка
   масштаба различия.
4. Сколько клиентов меняют решение при пороге 0.4613 (зона 17 %)
   и при пороге 1/3.

ЧЕГО СКРИПТ НЕ ДЕЛАЕТ БЕЗ --save
--------------------------------
Не пишет файл, не трогает models/, не перезаписывает scores.parquet
и quality.json. Без --save на диске не меняется ничего.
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

from src.procedure import DEFAULT_PARAMS, build_artifact  # noqa: E402

PROC = ROOT / "data" / "processed"
CANON = PROC / "features_dedup.parquet"
FULL = PROC / "features_full.parquet"
FEATS_JSON = ROOT / "models" / "feats.json"
PARAMS_JSON = ROOT / "docs" / "model_params_hgb.json"
OLD = ROOT / "models" / "hgb_final.joblib"
NEW = ROOT / "models" / "hgb_final_grouped.joblib"

THR_ZONE17 = 0.4613
THR_SERVICE = 1.0 / 3.0
MAIN_OFFSET = 1470
MAX_DIFF = 2
DROP = {"customer_id", "load_id", "churn", "churn_proba"}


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


def describe(name: str, s: np.ndarray) -> dict:
    s = np.asarray(s, dtype=float)
    r = np.round(s, 9)
    uniq = int(len(np.unique(r)))
    vc = pd.Series(r).value_counts()
    top_share = float(vc.iloc[0] / len(r)) if len(vc) else 0.0
    print(f"{name:<22} n={len(s)}  уникальных={uniq:>5}  "
          f"макс плато={int(vc.iloc[0]) if len(vc) else 0:>4} "
          f"({top_share:.1%})  макс={s.max():.4f}  "
          f">0.9={int((s >= 0.9).sum()):>4}")
    return {"n": len(s), "unique": uniq,
            "max_plateau": int(vc.iloc[0]) if len(vc) else 0,
            "max_value": float(s.max())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--nested", type=str, default=str(OLD),
                    help="куда положить прежний артефакт при --save")
    ap.add_argument("--inner", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    import joblib
    from sklearn.metrics import brier_score_loss
    from scipy.stats import spearmanr

    title("блок 0. база")
    canon = pd.read_parquet(CANON)
    canon = canon.assign(
        customer_id=pd.to_numeric(canon["customer_id"], errors="raise").astype(int))
    cid = canon["customer_id"].to_numpy()

    feats = json.loads(FEATS_JSON.read_text(encoding="utf-8"))
    absent = [c for c in feats if c not in canon.columns]
    if absent:
        raise SystemExit(f"в features_dedup нет признаков: {absent}")

    X = canon[feats].reset_index(drop=True)
    ymap = label_map(canon)
    y = np.array([ymap[int(c)] for c in cid], dtype=int)

    full = pd.read_parquet(FULL)
    full = full.assign(
        customer_id=pd.to_numeric(full["customer_id"], errors="raise").astype(int))
    roots = copy_groups(full, feats, MAX_DIFF)
    groups = np.array([roots[int(c)] for c in cid], dtype=np.int64)

    print(f"база {len(X)}, уходов {int(y.sum())}, преваленс {y.mean():.6f}")
    print(f"признаков {len(feats)}, групп копий {len(np.unique(groups))}")

    params = dict(DEFAULT_PARAMS)
    if PARAMS_JSON.exists():
        params.update(json.loads(PARAMS_JSON.read_text(encoding="utf-8")))
    print(f"параметры: {params}")

    title("блок 1. старый артефакт")
    if not OLD.exists():
        raise SystemExit(f"нет {OLD}")
    old = joblib.load(OLD)
    n_old = len(getattr(old, "calibrated_classifiers_", []))
    print(f"калиброванных моделей внутри: {n_old}")
    if n_old > 1:
        print("  это среднее нескольких моделей — процедура не та, "
              "что проверяется в CV")
    if old.n_features_in_ != len(feats):
        raise SystemExit(f"артефакт ждёт {old.n_features_in_} признаков, "
                         f"в наборе {len(feats)}")
    s_old = old.predict_proba(X)[:, 1]

    title("блок 2. новая процедура")
    new = build_artifact(X, y, groups, params, inner=a.inner,
                         seed=a.seed, verbose=True)
    s_new = new.predict_proba(X)[:, 1]

    title("блок 3. сравнение")
    rho = spearmanr(s_old, s_new).correlation
    print(f"Спирмен {rho:.6f}")
    print(f"макс |Δ| балла {np.abs(s_old - s_new).max():.6f}")
    print(f"среднее |Δ|     {np.abs(s_old - s_new).mean():.6f}")

    print()
    d_old = describe("старый артефакт", s_old)
    d_new = describe("новая процедура", s_new)

    print()
    b_old = float(brier_score_loss(y, s_old))
    b_new = float(brier_score_loss(y, s_new))
    b_const = float(y.mean() * (1 - y.mean()))
    print(f"Brier старый   {b_old:.4f}  skill {1 - b_old / b_const:.3f}")
    print(f"Brier новый    {b_new:.4f}  skill {1 - b_new / b_const:.3f}")
    print(f"Brier постоянный {b_const:.4f}")
    print("оба Brier in-sample: артефакт обучался на этих же 2006 строках, "
          "поэтому числа занижены и качество не сравнивают")

    title("блок 4. согласие решений")
    for thr, label in ((THR_ZONE17, "0.4613 (зона 17 %)"),
                       (THR_SERVICE, "1/3 (порог сервиса)")):
        a_old = s_old >= thr
        a_new = s_new >= thr
        diff = int((a_old != a_new).sum())
        print(f"порог {label:<22} старый {int(a_old.sum()):>4} контактов | "
              f"новый {int(a_new.sum()):>4} | расходятся {diff:>4} "
              f"({diff / len(y):.1%})")

    score = pd.read_parquet(PROC / "scores.parquet")
    score = score.assign(
        customer_id=pd.to_numeric(score["customer_id"], errors="raise").astype(int))
    m = (score[["customer_id", "churn_proba"]]
         .rename(columns={"churn_proba": "oof"})
         .merge(pd.DataFrame({"customer_id": cid,
                              "s_old": s_old, "s_new": s_new}),
                on="customer_id", how="inner"))
    if len(m) == len(y):
        print(f"\nСпирмен: старый артефакт ↔ OOF {spearmanr(m['s_old'], m['oof']).correlation:.4f}")
        print(f"Спирмен: новая процедура ↔ OOF {spearmanr(m['s_new'], m['oof']).correlation:.4f}")
        for thr, label in ((THR_ZONE17, "0.4613"), (THR_SERVICE, "1/3")):
            diff_new = int(((m["s_new"] >= thr) != (m["oof"] >= thr)).sum())
            diff_old = int(((m["s_old"] >= thr) != (m["oof"] >= thr)).sum())
            print(f"расходятся с OOF при {label:<8}: старый {diff_old:>4}, "
                  f"новый {diff_new:>4}")
    else:
        print("scores.parquet не сопоставлен по customer_id, сверка пропущена")

    if not a.save:
        title("итог")
        print("сухой прогон. ничего не записано.")
        print("запись: --save (прежний артефакт будет сохранён рядом)")
        return 0

    title("блок 5. запись")
    old_path = Path(a.nested)
    if old_path.exists():
        bak = old_path.with_name(
            old_path.stem + "_before_grouped" + old_path.suffix)
        if not bak.exists():
            old_path.rename(bak)
            print(f"прежний артефакт: {bak.relative_to(ROOT)}")
        else:
            print(f"резервная копия уже есть: {bak.relative_to(ROOT)}")

    joblib.dump(new, NEW)
    print(f"записан: {NEW.relative_to(ROOT)}")

    meta = {
        "версия": "hgb-37-isotonic-v2-grouped",
        "процедура": ("CalibratedClassifierCV(ensemble=False, method=isotonic) "
                      "над HGB; cv — групповые сплиты StratifiedGroupKFold"),
        "группировка_калибровки": True,
        "моделей_внутри": 1,
        "повторов_усреднения": 0,
        "признаков": int(len(feats)),
        "обучающих_строк": int(len(y)),
        "уходов": int(y.sum()),
        "параметры": params,
        "параметры_источник": "docs/model_params_hgb.json",
        "внутренних_фолдов": a.inner,
        "seed": a.seed,
        "спирмен_к_прежнему": round(float(rho), 6),
        "brier_in_sample": round(b_new, 6),
        "уникальных_баллов": d_new["unique"],
        "оговорка": ("калибровщик обучен на баллах моделей с 80 % данных, "
                     "применяется к модели на 100 %: небольшое смещение "
                     "калибровки, цена за совпадение процедуры с CV"),
    }
    meta_path = ROOT / "models" / "hgb_final_grouped.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    print(f"метаданные: {meta_path.relative_to(ROOT)}")
    print("\nдальше: src/api/main.py должен грузить hgb_final_grouped.joblib, "
          "затем make_artifacts --write и verify_zone")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
