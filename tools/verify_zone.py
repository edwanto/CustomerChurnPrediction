# -*- coding: utf-8 -*-
"""Проверка зоны 17 % на РАЗВЁРНУТОЙ модели в шести режимах.

    python tools/verify_zone.py            # сухой прогон
    python tools/verify_zone.py --write    # запись docs/zone_verification.csv

Зачем этот файл существует. make_artifacts.py даёт одну точечную оценку
зоны 17 %: precision 0.7918, recall 0.7357. Точечная оценка не отвечает
на вопрос комиссии «а если разбиение другое?». Здесь зона пересчитывается
в шести режимах (3 схемы фолдов x 2 блока seed'ов) и для каждого считается
интервал точности и полноты бутстрэпом ПО ГРУППАМ копий: копия не может
попасть в выборку без своей пары.

ЧТО ИСПРАВЛЕНО ОТНОСИТЕЛЬНО ПРЕЖНЕЙ ВЕРСИИ
-------------------------------------------
1. Модель обучается с параметрами из models/model_params_hgb.json, а не
   с умолчаниями sklearn. Прежняя версия вызывала
   HistGradientBoostingClassifier(random_state=0) — то есть проверяла
   модель, которой нет в проде: у sklearn max_iter 100, learning_rate 0.1,
   max_leaf_nodes 31, у развёрнутой — 800 / 0.05 / 63. На одинаковых
   условиях разница +0.05 AP, то есть прежние числа зоны описывали
   не тот объект. Теперь параметры читаются тем же способом, что
   в make_artifacts.py, и печатаются в шапке.

2. Калибровщик обучается на внутренних ГРУППАХ, а не через
   CalibratedClassifierCV(cv=3): внутренний cv там стратифицированный
   и о копиях не знает.

3. Разброс назван правильно. Прежний файл писал se = sd / sqrt(повторов),
   то есть стандартную ошибку СРЕДНЕГО по трём повторам. Это мера
   устойчивости разбиения, а не неопределённость оценки; она занижена
   примерно в 1.7 раза и, попав в отчёт, дала бы ложный запас.
   Здесь: sd_по_повторам (разброс между повторами) и полуширина
   бутстрэп-интервала (неопределённость) — разные поля, разные имена.

ДВЕ ВЕЛИЧИНЫ ЗАПАСА
-------------------
Порог зоны выбирается по данным (k = round(n * 0.17), порог = минимальный
балл среди отмеченных), поэтому он сам является оценкой. Считаются оба
варианта:

  запас_фикс   — порог взят из полного прогона и НЕ пересчитывается внутри
                 бутстрэп-выборки. Отвечает на вопрос «как покажет себя
                 порог, уже зашитый в сервис».
  запас_пересм — внутри каждой выборки порог пересчитывается заново.
                 Отвечает на вопрос «как покажет себя процедура выбора
                 порога».

Первый обычно оптимистичнее второго. В отчёт идёт ХУДШИЙ из двух.

ЧЕГО ФАЙЛ НЕ ДЕЛАЕТ
-------------------
Не пишет quality.json и thresholds.csv (это make_artifacts.py), не трогает
scores.parquet, не перезапускает сервис.

Встроенная сверка: режим «10 фолдов, блок 1» повторяет протокол
make_artifacts.py (seed 42, 43, 44). Его AP и порог должны совпасть
с quality.json до 1e-4, иначе один из файлов врёт — скрипт об этом скажет.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROC = ROOT / "data" / "processed"
DOCS = ROOT / "docs"
ARCHIVE = DOCS / "archive"

FULL = PROC / "features_full.parquet"
CANON = PROC / "features_dedup.parquet"
QJSON = PROC / "quality.json"
OUT = DOCS / "zone_verification.csv"
FEATS_JSON = ROOT / "models" / "feats.json"
PARAMS_JSON = DOCS / "model_params_hgb.json"

MAIN_OFFSET = 1470
MAX_DIFF = 2
ZONE_TARGET = 0.17
REQ_PRECISION = 0.70
REQ_RECALL = 0.65

# (имя режима, фолдов, базовый seed). Блок 1 совпадает с make_artifacts.py
# на 10 фолдах — это и есть встроенная сверка.
MODES = [
    ("5 фолдов, блок 1", 5, 42),
    ("5 фолдов, блок 2", 5, 142),
    ("10 фолдов, блок 1", 10, 42),
    ("10 фолдов, блок 2", 10, 142),
    ("15 фолдов, блок 1", 15, 42),
    ("15 фолдов, блок 2", 15, 142),
]

COUNTERS = ["order_count", "coupon_used", "hour_spend_on_app",
            "number_of_device_registered", "number_of_address",
            "warehouse_to_home", "order_amount_hike_fromlast_year"]
TIME_BOUND = ["cashback_amount", "day_since_last_order"]
TENURE_DERIVED = ["tenure", "flag_tenure_new", "flag_tenure_loyal",
                  "tenure_is_null"]
EXCLUDE_CORE = COUNTERS + TIME_BOUND + TENURE_DERIVED
DROP = {"customer_id", "load_id", "churn", "churn_proba"}

DEFAULT_PARAMS = {"min_samples_leaf": 20, "max_leaf_nodes": 63, "max_iter": 800,
                  "learning_rate": 0.05, "l2_regularization": 0.0}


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
    """Цепочки копий на смещении +1470. Словарь id -> корень."""
    cid = (pd.to_numeric(full["customer_id"], errors="raise")
             .astype(int).to_numpy())
    pos = {int(c): i for i, c in enumerate(cid)}
    Xs = full[feats].astype(str).to_numpy()
    uf = UnionFind()
    for c in pos:
        uf.find(c)
    edges = 0
    for c, i in pos.items():
        j = pos.get(c + MAIN_OFFSET)
        if j is None:
            continue
        if int((Xs[i] != Xs[j]).sum()) <= max_diff:
            uf.union(int(cid[i]), int(cid[j]))
            edges += 1
    roots = {int(c): uf.find(int(c)) for c in cid}
    print(f"цепочки копий: {len(set(roots.values()))} групп, "
          f"{edges} рёбер на {len(roots)} строк")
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


def hgb(params: dict):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(**params, random_state=42)


def fit_calibrated(Xtr, ytr, gtr, params: dict, inner: int, seed: int):
    """Модель + изотонная калибровка на внутренних ГРУППАХ."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.model_selection import StratifiedGroupKFold

    k = max(2, min(inner, len(np.unique(gtr))))
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    raw = np.zeros(len(ytr))
    for tr, te in cv.split(Xtr, ytr, gtr):
        m = hgb(params)
        m.fit(Xtr.iloc[tr], ytr[tr])
        raw[te] = m.predict_proba(Xtr.iloc[te])[:, 1]

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(raw, ytr)

    final = hgb(params)
    final.fit(Xtr, ytr)
    return final, iso


def oof_vector(X, y, groups, params, folds, seed, inner) -> np.ndarray:
    """Внефолдовый калиброванный вектор для одного разбиения."""
    from sklearn.model_selection import StratifiedGroupKFold

    n = len(y)
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    col = np.zeros(n)
    for tr, te in cv.split(X, y, groups):
        model, iso = fit_calibrated(X.iloc[tr], y[tr], groups[tr],
                                    params, inner, seed)
        col[te] = iso.predict(model.predict_proba(X.iloc[te])[:, 1])
    return col


def zone_threshold(s: np.ndarray, frac: float) -> tuple[float, int]:
    """Порог = минимальный балл среди отмеченных (порядковая статистика)."""
    k = max(1, int(round(len(s) * frac)))
    order = np.argsort(-s, kind="mergesort")
    return float(s[order[:k]].min()), k


def pr_at(y: np.ndarray, s: np.ndarray, thr: float) -> tuple[float, float, int]:
    pred = s >= thr
    n_pred = int(pred.sum())
    if n_pred == 0 or y.sum() == 0:
        return 0.0, 0.0, n_pred
    tp = int(y[pred].sum())
    return tp / n_pred, tp / int(y.sum()), n_pred


def bootstrap_pr(y, s, groups, thr, frac, n_boot, seed=2026):
    """Интервалы precision и recall бутстрэпом по группам копий.

    Возвращает два набора: с порогом, зафиксированным на полном прогоне,
    и с пересчитанным внутри выборки. Второй обычно ниже.
    """
    gv = np.unique(groups)
    ib = {g: np.flatnonzero(groups == g) for g in gv}
    rng = np.random.default_rng(seed)

    fix_p, fix_r, rec_p, rec_r = [], [], [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(gv), size=len(gv))
        idx = np.concatenate([ib[gv[i]] for i in pick])
        yb, sb = y[idx], s[idx]
        if yb.sum() == 0:
            continue

        p, r, _ = pr_at(yb, sb, thr)
        if p > 0:
            fix_p.append(p)
            fix_r.append(r)

        thr_b, _ = zone_threshold(sb, frac)
        p2, r2, _ = pr_at(yb, sb, thr_b)
        if p2 > 0:
            rec_p.append(p2)
            rec_r.append(r2)

    def ci(v):
        return ((float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
                if v else (0.0, 0.0))

    return {"fix": (ci(fix_p), ci(fix_r)), "rec": (ci(rec_p), ci(rec_r))}


def archive(path: Path, stamp: str) -> Path | None:
    if not path.exists():
        return None
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    dst = ARCHIVE / f"{path.stem}_{stamp}{path.suffix}"
    shutil.copy2(path, dst)
    return dst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--inner", type=int, default=3)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--max-diff", type=int, default=MAX_DIFF)
    a = ap.parse_args()

    # ------------------------------------------------------------ блок 0
    title("блок 0. база и параметры")

    canon = pd.read_parquet(CANON)
    canon = canon.assign(
        customer_id=pd.to_numeric(canon["customer_id"], errors="raise").astype(int))
    cid_num = canon["customer_id"].to_numpy()

    if FEATS_JSON.exists():
        feats = json.loads(FEATS_JSON.read_text(encoding="utf-8"))
        absent = [c for c in feats if c not in canon.columns]
        if absent:
            raise SystemExit(f"в features_dedup нет признаков: {absent}")
        print(f"порядок признаков из {FEATS_JSON.name}: {len(feats)}")
    else:
        feats = [c for c in canon.columns if c not in DROP]
        print(f"feats.json нет, порядок из parquet: {len(feats)}")

    core = [c for c in feats if c not in EXCLUDE_CORE]
    missing = [c for c in EXCLUDE_CORE if c not in feats]
    print(f"признаков {len(feats)}, ядро CORE {len(core)}")
    if missing:
        print(f"  имён из списка исключений нет в наборе: {missing}")
    if len(core) != 24:
        print(f"  ВНИМАНИЕ: ядро {len(core)}, в ноутбуке 24")

    full = pd.read_parquet(FULL)
    full = full.assign(
        customer_id=pd.to_numeric(full["customer_id"], errors="raise").astype(int))
    f_absent = [c for c in feats if c not in full.columns]
    if f_absent:
        raise SystemExit(f"в features_full нет признаков: {f_absent}")

    roots = copy_groups(full, feats, a.max_diff)

    Xp = canon[feats].reset_index(drop=True)
    ymap = label_map(canon)
    if not ymap:
        raise SystemExit("меток не найдено")
    lost = [int(c) for c in cid_num if int(c) not in ymap]
    if lost:
        raise SystemExit(f"нет метки для {len(lost)} профилей, "
                         f"например {lost[:5]}")
    yp = np.array([ymap[int(c)] for c in cid_num], dtype=int)

    g_absent = [int(c) for c in cid_num if int(c) not in roots]
    if g_absent:
        raise SystemExit(f"нет группы для {len(g_absent)} профилей")
    groups = np.array([roots[int(c)] for c in cid_num], dtype=np.int64)

    print(f"база решения {len(Xp)}, уходов {int(yp.sum())}, "
          f"преваленс {yp.mean():.6f}")
    print(f"групп копий {len(np.unique(groups))} на {len(Xp)} профилей")

    if len(Xp) != 2006 or int(yp.sum()) != 367:
        raise SystemExit(f"база не совпала: {len(Xp)} строк, "
                         f"{int(yp.sum())} уходов")

    params = dict(DEFAULT_PARAMS)
    if PARAMS_JSON.exists():
        params.update(json.loads(PARAMS_JSON.read_text(encoding="utf-8")))
        params_src = PARAMS_JSON.name
    else:
        params_src = "умолчания проекта"
    print(f"параметры ({params_src}): {params}")
    print(f"зона {ZONE_TARGET:.0%}, требования P >= {REQ_PRECISION:.2f}, "
          f"R >= {REQ_RECALL:.2f}")
    print(f"режимов {len(MODES)}, повторов {a.repeats}, "
          f"пересборок {a.boot}")

    # ------------------------------------------------------------ блок 1
    title("блок 1. шесть режимов")

    results = []
    for name, folds, base_seed in MODES:
        print(f"\n{name}")
        vecs = []
        for r in range(a.repeats):
            seed = base_seed + r
            v = oof_vector(Xp, yp, groups, params, folds, seed, a.inner)
            vecs.append(v)
            print(f"  seed {seed}: AP вектора "
                  f"{_ap(yp, v):.4f}")
        score = np.mean(vecs, axis=0)
        ap_vec = _ap(yp, score)
        thr, n_top = zone_threshold(score, ZONE_TARGET)
        prec, rec, _ = pr_at(yp, score, thr)
        ci = bootstrap_pr(yp, score, groups, thr, ZONE_TARGET, a.boot)

        (p_lo_f, p_hi_f), (r_lo_f, r_hi_f) = ci["fix"]
        (p_lo_r, p_hi_r), (r_lo_r, r_hi_r) = ci["rec"]

        # худший из двух вариантов: в отчёт идёт он
        p_lo = min(p_lo_f, p_lo_r)
        r_lo = min(r_lo_f, r_lo_r)
        margin_p = p_lo - REQ_PRECISION
        margin_r = r_lo - REQ_RECALL

        results.append({
            "режим": name, "фолдов": folds, "seed": base_seed,
            "повторов": a.repeats, "ap": ap_vec, "порог_17": thr,
            "клиентов": n_top, "precision": prec, "recall": rec,
            "p_low": p_lo, "p_high": max(p_hi_f, p_hi_r),
            "r_low": r_lo, "r_high": max(r_hi_f, r_hi_r),
            "p_low_фикс": p_lo_f, "p_low_пересм": p_lo_r,
            "r_low_фикс": r_lo_f, "r_low_пересм": r_lo_r,
            "запас_p": margin_p, "запас_r": margin_r,
            "держится": bool(margin_p > 0 and margin_r > 0),
        })

        print(f"  AP {ap_vec:.4f} | порог {thr:.4f} | {n_top} клиентов")
        print(f"  P {prec:.4f} [{p_lo_f:.4f} фикс / {p_lo_r:.4f} пересм]"
              f"  запас {margin_p:+.4f}")
        print(f"  R {rec:.4f} [{r_lo_f:.4f} фикс / {r_lo_r:.4f} пересм]"
              f"  запас {margin_r:+.4f}")
        print(f"  {'ДЕРЖИТСЯ' if margin_p > 0 and margin_r > 0 else 'НЕ ДЕРЖИТСЯ'}")

    # ------------------------------------------------------------ блок 2
    title("блок 2. итог")

    n_ok = sum(r["держится"] for r in results)
    worst_p = min(results, key=lambda r: r["запас_p"])
    worst_r = min(results, key=lambda r: r["запас_r"])
    worst_ap = min(results, key=lambda r: r["ap"])

    print(f"{'режим':<20}{'AP':>8}{'порог':>9}{'P':>8}{'P_low':>8}"
          f"{'R':>8}{'R_low':>8}{'зап.P':>9}{'зап.R':>9}")
    for r in results:
        print(f"{r['режим']:<20}{r['ap']:>8.4f}{r['порог_17']:>9.4f}"
              f"{r['precision']:>8.4f}{r['p_low']:>8.4f}"
              f"{r['recall']:>8.4f}{r['r_low']:>8.4f}"
              f"{r['запас_p']:>+9.4f}{r['запас_r']:>+9.4f}")

    print(f"\nзона {ZONE_TARGET:.0%} держится в {n_ok} из {len(results)} режимов")
    print(f"минимальный запас precision {worst_p['запас_p']:+.4f} "
          f"({worst_p['режим']})")
    print(f"минимальный запас recall    {worst_r['запас_r']:+.4f} "
          f"({worst_r['режим']})")
    print(f"минимальный AP              {worst_ap['ap']:.4f} "
          f"({worst_ap['режим']})")

    if n_ok < len(results):
        print("\nВНИМАНИЕ: зона не подтверждена во всех режимах. "
              "В отчёт идёт число подтверждённых, а не худшее из красивого.")

    # ------------------------------------------- встроенная сверка
    title("блок 3. сверка с quality.json")
    if QJSON.exists():
        q = json.loads(QJSON.read_text(encoding="utf-8"))
        ref_ap = q.get("ap_калиброванного")
        ref_thr = (q.get("зона_17") or {}).get("порог")
        ref_folds = q.get("фолдов")
        ref_rep = q.get("повторов")
        match = next((r for r in results
                      if r["фолдов"] == ref_folds
                      and r["seed"] == 42), None)

        if ref_ap is None or ref_thr is None:
            print("в quality.json нет ap_калиброванного или зона_17.порог")
        elif match is None:
            print(f"quality.json снят на {ref_folds} фолдах, "
                  f"такого режима нет в MODES — сверка невозможна")
        else:
            d_ap = abs(match["ap"] - float(ref_ap))
            d_thr = abs(match["порог_17"] - float(ref_thr))
            print(f"режим сверки: {match['режим']} "
                  f"(quality.json: {ref_folds} фолдов, {ref_rep} повторов)")
            print(f"AP     {match['ap']:.6f} против {float(ref_ap):.6f}, "
                  f"разница {d_ap:.2e}")
            print(f"порог  {match['порог_17']:.6f} против "
                  f"{float(ref_thr):.6f}, разница {d_thr:.2e}")
            if d_ap > 1e-4 or d_thr > 1e-4:
                print("\nВНИМАНИЕ: расхождение. Один из файлов описывает "
                      "не ту модель. Проверить model_params_hgb.json "
                      "и число повторов.")
            else:
                print("\nсовпало: quality.json и этот файл описывают "
                      "одну и ту же модель")
    else:
        print("quality.json не найден, сверка пропущена")

    # ------------------------------------------------------------ запись
    df = pd.DataFrame([{
        "режим": r["режим"], "фолдов": r["фолдов"], "seed": r["seed"],
        "повторов": r["повторов"], "ap": round(r["ap"], 6),
        "порог_17": round(r["порог_17"], 6), "клиентов": r["клиентов"],
        "precision": round(r["precision"], 6), "recall": round(r["recall"], 6),
        "p_low": round(r["p_low"], 6), "p_high": round(r["p_high"], 6),
        "r_low": round(r["r_low"], 6), "r_high": round(r["r_high"], 6),
        "p_low_фикс": round(r["p_low_фикс"], 6),
        "p_low_пересм": round(r["p_low_пересм"], 6),
        "r_low_фикс": round(r["r_low_фикс"], 6),
        "r_low_пересм": round(r["r_low_пересм"], 6),
        "запас_p": round(r["запас_p"], 6),
        "запас_r": round(r["запас_r"], 6),
        "держится": r["держится"],
    } for r in results])

    if not a.write:
        print("\n" + "-" * 62)
        print(df.to_string(index=False))
        print("-" * 62)
        print("сухой прогон. ничего не записано. запись: --write")
        return 0

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    b = archive(OUT, stamp)
    if b:
        print(f"архив: {b.relative_to(ROOT)}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"\nзаписано: {OUT.relative_to(ROOT)}")

    print("\nдальше: перенести запас в report.md и stability.md, "
          "затем make_artifacts.py --write")
    return 0


def _ap(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s))


if __name__ == "__main__":
    raise SystemExit(main())
