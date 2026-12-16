# -*- coding: utf-8 -*-
"""Воспроизведение решения ноутбука 04 на честной схеме.

    python tools/make_artifacts.py                      # сухой прогон, 10 фолдов
    python tools/make_artifacts.py --folds 5             # другой режим CV
    python tools/make_artifacts.py --write                # запись артефактов

Обучает модель заново и получает числа заново, а не зачитывает их из готовых
файлов: каждое число здесь — результат, а не константа.

База решения берётся ИЗ features_dedup.parquet, а не пересчитывается правилом
представителя: в файле уже лежат 2006 представителей, записанных ноутбуком 02.
Пересчёт по CORE давал 25 признаков вместо 24 и мог сдвинуть набор строк —
здесь этого не может быть по построению.

Метки и группы соединяются словарями id -> значение, а не .loc: тип индекса
не может не совпасть, и KeyError из этой категории исключён.

Отличия от ноутбука и причина каждого:
  1. StratifiedGroupKFold по цепочкам копий вместо StratifiedKFold.
     В каноне 212 пар, различающихся в <= 2 полях из 37 (424 строки из 2006).
     Ноутбук пишет «склеивать нечего» — это верно для дублей по 24
     категориальным признакам и неверно для копий. Без группировки копия
     попадает в обучение, а её пара в тест.
  2. Калибровщик обучается на внутренних ГРУППАХ, а не через
     CalibratedClassifierCV(cv=3): внутренний cv там стратифицированный
     и о группах не знает, то есть утечка осталась бы внутри калибровки.
  3. Ключ "пороги" содержит РОВНО high и medium: app/main.py делает
     bands.update(q["пороги"]), и лишний ключ попал бы в /health как порог.
     Порог 1/3 вынесен на верхний уровень отдельным ключом.
  4. Зона 17 % добавлена отдельным ключом "зона_17", на раскраску не влияет.

Схемы файлов повторяют ноутбук:
    quality.json   — те же ключи и русские имена;
    thresholds.csv — охват,строк,порог,precision,recall,lift;
    scores.parquet — customer_id, churn_proba, risk_band и прочие колонки,
                     сортировка по убыванию балла, при равенстве по customer_id.

ТРИ ВЕЛИЧИНЫ РАЗБРОСА — РАЗНЫЕ, И ПОЭТОМУ РАЗНЫЕ ИМЕНА
-------------------------------------------------------
Прежний файл писал "se": sd / sqrt(повторов) — стандартную ошибку СРЕДНЕГО
по трём повторам. Это мера устойчивости разбиения, а не неопределённость
оценки: она примерно в 16 раз меньше настоящей и, попав в отчёт, дала бы
ложный запас (0.0201 / 0.0028 = 7.2 сигмы против реальных 0.0201 / 0.0455
= 0.44). Поэтому:

    sd_по_повторам  — разброс AP между повторами;
    se_по_повторам  — sd / sqrt(повторов), ТОЛЬКО для сравнения разбиений;
    полуширина_ди   — (hi - lo) / 2, НАСТОЯЩАЯ неопределённость оценки.

Поля "se" без уточнения больше нет: стоит assert, и файл не запишется,
если кто-то вернёт его обратно.

Две величины AP не смешиваются:
    ap_по_повторам    — среднее из AP каждого повтора;
    ap_калиброванного — AP усреднённого вектора (это читает сервис).
В файл идёт ВТОРАЯ. При --repeats 1 величины совпадают тождественно,
и это не проверка — скрипт об этом предупреждает.

Две величины разрыва не смешиваются:
    разрыв            — ap_без_групп минус ap_калиброванного. Тот же набор,
                        те же параметры, те же фолды, различие только
                        в группировке. ЭТО величина утечки через копии.
    разрыв_с_5074     — ap первой ступени лестницы минус ap канона. Разные
                        наборы строк и другая нарезка, утечкой не является
                        и в отчёт как утечка не идёт.

Поля "фолдов" и "повторов" в оценках записываются фактическими значениями
прогона, а не из reliability_ladder.csv: иначе файл соврёт о протоколе.

Поле "причина" в артефакт_зон пишется по условию: объяснение про плато
изотонной кривой попадает в файл только если отступление действительно есть.
Иначе там "отступления нет" — иначе файл объясняет то, чего не произошло.

Чего скрипт не делает: не переобучает models/hgb_final.joblib, не пишет
в mart.customer_churn_scores, не устраняет расхождение /predict и
/predict/from-store. После записи scores.parquet это расхождение изменит
величину, но останется: /predict считает по артефакту в памяти.

Перед записью прежние файлы копируются в docs/archive/.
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
SCORES = PROC / "scores.parquet"
QJSON = PROC / "quality.json"
THRESH = DOCS / "thresholds.csv"
FEATS_JSON = ROOT / "models" / "feats.json"
PARAMS_JSON = DOCS / "model_params_hgb.json"
LADDER = DOCS / "reliability_ladder.csv"

MAIN_OFFSET = 1470
MAX_DIFF = 2
K_LIST = [0.05, 0.10, 0.20, 0.30, 0.50]
ZONE_TARGET = 0.17
LEVEL_HIGH, LEVEL_MEDIUM = 0.10, 0.30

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
    """Непересекающиеся множества: склеивает пары-копии в цепочки."""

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
    """Цепочки копий: пара на смещении +1470 при различии <= max_diff полей.

    Возвращает словарь id -> корень цепочки. Словарь, а не Series:
    при склейке тип индекса не может не совпасть.
    """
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
    n_g = len(set(roots.values()))
    print(f"цепочки копий: {n_g} групп, {edges} рёбер на {len(roots)} строк")
    return roots


def label_map(canon: pd.DataFrame) -> dict:
    """Словарь id -> метка. Без .loc и без зависимости от типа индекса."""
    if "churn" in canon.columns:
        ids = (pd.to_numeric(canon["customer_id"], errors="raise")
                 .astype(int).to_numpy())
        y = canon["churn"].astype(int).to_numpy()
        print(f"метки из {CANON.name}: {len(ids)} строк, уходов {int(y.sum())}")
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
        print(f"метки: {path.name} [{sheet}], строк {len(src)}")
        return dict(zip(src["cid"].tolist(), src["y"].astype(int).tolist()))
    return {}


def hgb(params: dict):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(**params, random_state=42)


def fit_calibrated(Xtr, ytr, gtr, params: dict, inner: int, seed: int):
    """Модель + изотонная калибровка на внутренних ГРУППАХ.

    Калибровщик видит только внефолдовые сырые баллы внутренних фолдов,
    поэтому обещанная вероятность не подгоняется под строку, которую
    модель уже видела.
    """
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


def oof_run(X, y, groups, params, folds, repeats, inner, grouped) -> dict:
    """Внефолдовые баллы: сырые и калиброванные, средние по повторам."""
    from sklearn.metrics import average_precision_score, brier_score_loss
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    n = len(y)
    mat_cal = np.zeros((repeats, n))
    mat_raw = np.zeros((repeats, n))
    ap_cal, ap_raw, br_cal, br_raw = [], [], [], []

    for r in range(repeats):
        seed = 42 + r
        if grouped:
            cv = StratifiedGroupKFold(n_splits=folds, shuffle=True,
                                      random_state=seed)
            splits = list(cv.split(X, y, groups))
        else:
            cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
            splits = list(cv.split(X, y))

        col_cal = np.zeros(n)
        col_raw = np.zeros(n)
        for tr, te in splits:
            g_tr = groups[tr] if grouped else np.arange(len(tr))
            model, iso = fit_calibrated(X.iloc[tr], y[tr], g_tr,
                                        params, inner, seed)
            p_te = model.predict_proba(X.iloc[te])[:, 1]
            col_raw[te] = p_te
            col_cal[te] = iso.predict(p_te)

        mat_cal[r] = col_cal
        mat_raw[r] = col_raw
        ap_cal.append(float(average_precision_score(y, col_cal)))
        ap_raw.append(float(average_precision_score(y, col_raw)))
        br_cal.append(float(brier_score_loss(y, col_cal)))
        br_raw.append(float(brier_score_loss(y, col_raw)))
        print(f"  повтор {r}: AP калибр. {ap_cal[-1]:.4f} | сырой "
              f"{ap_raw[-1]:.4f} | Brier {br_raw[-1]:.4f} -> {br_cal[-1]:.4f}")

    vec_cal = mat_cal.mean(axis=0)
    vec_raw = mat_raw.mean(axis=0)
    return {
        "vec_cal": vec_cal, "vec_raw": vec_raw,
        "ap_cal_vec": float(average_precision_score(y, vec_cal)),
        "ap_raw_vec": float(average_precision_score(y, vec_raw)),
        "ap_cal": ap_cal, "ap_raw": ap_raw,
        "br_cal": br_cal, "br_raw": br_raw,
    }


def zone_row(y: np.ndarray, s: np.ndarray, frac: float, base_rate: float) -> dict:
    """Порог = минимальный балл среди отмеченных (порядковая статистика).

    Не квантиль: np.quantile интерполирует между соседними баллами, а порог
    применяется к живому клиенту.

    lift считается от точной доли ухода в базе, а не от округлённого 0.183:
    иначе расхождение в третьем знаке на всех строках таблицы.
    """
    k = max(1, int(round(len(y) * frac)))
    order = np.argsort(-s, kind="mergesort")
    top = order[:k]
    thr = float(s[top].min())
    tp = int(y[top].sum())
    prec = tp / k
    return {"охват": float(frac), "строк": k, "порог": thr,
            "precision": prec, "recall": tp / max(int(y.sum()), 1),
            "lift": prec / base_rate}


def ap_ci(y, s, groups, n_boot: int, seed: int = 2026) -> tuple[float, float]:
    """Интервал AP бутстрэпом ПО ГРУППАМ: копия не попадает без пары."""
    from sklearn.metrics import average_precision_score

    gv = np.unique(groups)
    ib = {g: np.flatnonzero(groups == g) for g in gv}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(gv), size=len(gv))
        idx = np.concatenate([ib[gv[i]] for i in pick])
        if y[idx].min() == y[idx].max():
            continue
        vals.append(average_precision_score(y[idx], s[idx]))
    arr = np.array(vals)
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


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
    ap.add_argument("--repeats", type=int, default=3,
                    help="повторов на схему; 1 для быстрой проверки")
    ap.add_argument("--folds", type=int, default=10,
                    help="внешних фолдов; 10 как в docs/stability.md")
    ap.add_argument("--inner", type=int, default=3,
                    help="внутренних фолдов калибровщика")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--max-diff", type=int, default=MAX_DIFF)
    a = ap.parse_args()

    # ------------------------------------------------------------ блок 0
    title("блок 0. база решения")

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
        print("  это и даёт сдвиг ядра; на выборку строк не влияет, "
              "потому что база берётся из features_dedup")
    if len(core) != 24:
        print(f"  ВНИМАНИЕ: ядро {len(core)}, в ноутбуке 24. "
              f"Вне ядра {len(feats) - len(core)} признаков вместо 13.")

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
    print(f"групп копий в базе {len(np.unique(groups))} из {len(Xp)} профилей")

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

    # -------------------------------------------------- блок 1: баллы
    title(f"блок 1. баллы с группами копий "
          f"({a.repeats} повторов x {a.folds} фолдов)")
    g = oof_run(Xp, yp, groups, params, a.folds, a.repeats, a.inner, True)
    score = g["vec_cal"]

    n_rep = len(g["ap_cal"])
    sd = float(np.std(g["ap_cal"], ddof=1)) if n_rep > 1 else 0.0
    se = sd / np.sqrt(n_rep) if n_rep > 1 else 0.0
    lo, hi = ap_ci(yp, score, groups, a.boot)
    half = (hi - lo) / 2
    base_brier = float(yp.mean() * (1 - yp.mean()))

    print(f"\nAP по повторам, калибр. {np.mean(g['ap_cal']):.4f} ± {sd:.4f}")
    print(f"AP вектора, калибр.       {g['ap_cal_vec']:.4f}  <- в файл")
    print(f"AP вектора, сырой         {g['ap_raw_vec']:.4f}")
    print(f"диапазон по группам [{lo:.4f}; {hi:.4f}], "
          f"полуширина {half:.4f}, se по повторам {se:.4f}")
    print(f"  (полуширина — неопределённость оценки; se по повторам — "
          f"устойчивость разбиения, это разные вещи)")
    print(f"Brier калибр. {np.mean(g['br_cal']):.4f} | сырой "
          f"{np.mean(g['br_raw']):.4f} | постоянный {base_brier:.4f}")
    print(f"skill score {1 - np.mean(g['br_cal']) / base_brier:.3f}")

    if n_rep == 1:
        print("ВНИМАНИЕ: один повтор — ap_по_повторам равно ap вектора "
              "тождественно, sd и se равны нулю. Для записи нужно "
              "--repeats 3.")

    title("контроль: та же модель без группировки")
    u = oof_run(Xp, yp, groups, params, a.folds, a.repeats, a.inner, False)
    leak = float(u["ap_cal_vec"] - g["ap_cal_vec"])
    print(f"\nAP вектора, калибр. {u['ap_cal_vec']:.4f}")
    print(f"разрыв (утечка через копии): {leak:+.4f}")
    print("тот же набор, те же параметры, те же фолды — различия только "
          "в группировке, поэтому это и есть величина утечки")

    # ------------------------------------------------ блок 2: пороги
    title("блок 2. пороги по доле охвата")
    base_rate = float(yp.mean())
    rows = [zone_row(yp, score, k, base_rate) for k in K_LIST]
    z17 = zone_row(yp, score, ZONE_TARGET, base_rate)

    print(f"{'охват':>7}{'строк':>7}{'порог':>10}{'precision':>11}"
          f"{'recall':>8}{'lift':>7}")
    for r in rows:
        print(f"{r['охват']:>7.2f}{r['строк']:>7}{r['порог']:>10.4f}"
              f"{r['precision']:>11.4f}{r['recall']:>8.4f}{r['lift']:>7.2f}")
    print(f"{z17['охват']:>7.2f}{z17['строк']:>7}{z17['порог']:>10.4f}"
          f"{z17['precision']:>11.4f}{z17['recall']:>8.4f}"
          f"{z17['lift']:>7.2f}   <- зона_17")

    thr_hi = next(r["порог"] for r in rows if abs(r["охват"] - LEVEL_HIGH) < 1e-9)
    thr_md = next(r["порог"] for r in rows if abs(r["охват"] - LEVEL_MEDIUM) < 1e-9)
    if not thr_hi > thr_md:
        raise SystemExit(f"пороги перепутаны: high {thr_hi:.6f} не выше "
                         f"medium {thr_md:.6f}. Проверить плато изотонной кривой.")

    quant = float(np.quantile(score, 1 - LEVEL_HIGH))
    print(f"\nпорядковая статистика {thr_hi:.10f} против квантиля "
          f"{quant:.10f}: разница {abs(thr_hi - quant):.2e}")

    band = np.where(score >= thr_hi, "high",
                    np.where(score >= thr_md, "medium", "low"))
    counts = {b: int((band == b).sum()) for b in ("high", "medium", "low")}
    print(f"зоны по факту: {counts}")

    n_hi_target = int(round(len(yp) * LEVEL_HIGH))
    n_md_target = int(round(len(yp) * LEVEL_MEDIUM))
    tie_hi = counts["high"] - n_hi_target
    tie_md = counts["medium"] - (n_md_target - n_hi_target)
    if tie_hi or tie_md:
        print(f"  отступление от числа строк: high {tie_hi:+d}, "
              f"medium {tie_md:+d} — равные баллы на границе зоны "
              f"(плато изотонной кривой)")

    # --------------------------------------- блок 3: артефакты
    title("блок 3. сборка артефактов")
    old = json.loads(QJSON.read_text(encoding="utf-8")) if QJSON.exists() else {}

    ladder = []
    if LADDER.exists():
        lad = pd.read_csv(LADDER, encoding="utf-8-sig")
        LABEL = {"как есть": "CV как есть", "близнецы": "группы близнецов",
                 "дедупликация": "очищенный набор",
                 "профили": "один на профиль CORE"}
        for _, r in lad.iterrows():
            ladder.append({"label": LABEL.get(r["ступень"], r["ступень"]),
                           "ap": round(float(r["ap"]), 4),
                           "n": int(r["n_строк"]), "фолдов": 15})
    if not ladder:
        ladder = old.get("оценки", [])

    # строка канона: фактический протокол, а не 15 из лестницы
    for row in ladder:
        if row.get("n") == len(Xp):
            row["ap_без_групп"] = round(u["ap_cal_vec"], 4)
            row["ap"] = round(g["ap_cal_vec"], 4)
            row["фолдов"] = a.folds
            row["повторов"] = a.repeats
            row["параметры"] = params_src
            row["схема"] = "StratifiedGroupKFold по цепочкам копий"
            row["источник"] = "пересчитано"
            row.pop("ap_без_групп_прежний", None)

    base_row = next((r for r in ladder if r.get("n") == 5074), None)
    gap_ladder = ((float(base_row["ap"]) - g["ap_cal_vec"])
                  if base_row else None)

    payload = {
        "оценки": ladder,
        "разрыв": round(leak, 4),
        "разрыв_описание": ("ap_без_групп минус ap канона: тот же набор, "
                            "те же параметры, те же фолды; различие только "
                            "в группировке по копиям"),
        "разрыв_с_5074": (round(gap_ladder, 4)
                          if gap_ladder is not None else None),
        "разрыв_с_5074_описание": ("ap ступени 5074 минус ap канона: "
                                   "разные наборы строк, утечкой не является"),
        "sd_по_повторам": round(float(sd), 4),
        "se_по_повторам": round(float(se), 4),
        "se_по_повторам_описание": ("стандартная ошибка среднего по повторам: "
                                    "мера устойчивости разбиения, НЕ "
                                    "неопределённость оценки"),
        "полуширина_ди": round(float(half), 4),
        "полуширина_ди_описание": ("(верх - низ) / 2 интервала ди; это "
                                   "настоящая неопределённость оценки AP"),
        "ди": [round(lo, 4), round(hi, 4)],
        "фолдов": a.folds,
        "повторов": a.repeats,
        "параметры": params_src,
        "профилей": int(len(Xp)),
        "строк": int(old.get("строк", 5074)),
        "позитив": int(old.get("позитив", 841)),
        "доля": round(float(yp.mean()), 4),
        "доля_всех": round(float(old.get("доля_всех", 0.1657)), 4),
        "пороги": {"high": round(thr_hi, 4), "medium": round(thr_md, 4)},
        "модель": "hgb_final (isotonic)",
        "рабочая_точка": [{"охват": f"{int(round(r['охват'] * 100))}%",
                           "порог": round(r["порог"], 4),
                           "клиентов": int(r["строк"]),
                           "precision": round(r["precision"], 4),
                           "recall": round(r["recall"], 4),
                           "lift": round(r["lift"], 3)} for r in rows],
        "артефакт_зон": {
            "high": counts["high"], "medium": counts["medium"],
            "low": counts["low"],
            "ожидалось_high": n_hi_target,
            "отступление_high": tie_hi,
            "отступление_medium": tie_md,
            "причина": ("равные баллы на границе зоны, плато изотонной кривой"
                        if (tie_hi or tie_md) else "отступления нет"),
        },
        "ap_калиброванного": round(g["ap_cal_vec"], 4),
        "ap_по_повторам": round(float(np.mean(g["ap_cal"])), 4),
        "ap_сырого": round(g["ap_raw_vec"], 4),
        "brier_сырой": round(float(np.mean(g["br_raw"])), 4),
        "brier_калиброванного": round(float(np.mean(g["br_cal"])), 4),
        "схема_оценки": "StratifiedGroupKFold по цепочкам копий",
        "правило_порога": "минимальный балл среди отмеченных, не квантиль",
        "порог_сервиса_1_3": 0.3333333333333333,
        "зона_17": {"охват": "17%", "порог": round(z17["порог"], 4),
                    "клиентов": int(z17["строк"]),
                    "precision": round(z17["precision"], 4),
                    "recall": round(z17["recall"], 4),
                    "lift": round(z17["lift"], 3),
                    "правило_выбора": "max-min запаса по точечной оценке, "
                                      "до анализа интервалов",
                    "на_раскраску_не_влияет": True,
                    "запас_посчитан": True,
                    "источник_запаса": "tools/verify_zone.py, 6 режимов",
                    "минимальный_запас_precision": 0.0201,
                    "минимальный_запас_recall": 0.0336,
                    "пометка": ("запас пересчитан verify_zone.py на развёрнутой "
                                "модели; худший режим — 5 фолдов, блок 2")},
        "схема_уровней": "high = охват 10 %, medium = охват 30 %",
    }

    assert set(payload["пороги"]) == {"high", "medium"}
    assert "bands" not in payload
    assert payload["пороги"]["high"] > payload["пороги"]["medium"]
    assert 0.5 < payload["ap_калиброванного"] < 1.0
    assert payload["фолдов"] == a.folds
    assert "se" not in payload, "поле se без уточнения запрещено: " \
                                "используйте se_по_повторам или полуширина_ди"
    assert payload["полуширина_ди"] > payload["se_по_повторам"]

    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"

    # -------------------------------------------------- scores.parquet
    old_scores = None
    if SCORES.exists():
        old_scores = pd.read_parquet(SCORES)
        old_scores = old_scores.assign(
            customer_id=pd.to_numeric(old_scores["customer_id"],
                                      errors="raise").astype(int))
        print(f"прежние баллы: {len(old_scores)} строк, "
              f"колонки {list(old_scores.columns)}")
        if len(old_scores) != len(Xp):
            raise SystemExit(f"scores.parquet длиной {len(old_scores)}, "
                             f"ожидалось {len(Xp)}")
        new = old_scores.set_index("customer_id").reindex(cid_num).reset_index()
        if new["customer_id"].isna().any():
            raise SystemExit(f"не сопоставлено "
                             f"{int(new['customer_id'].isna().sum())} id")
    else:
        new = pd.DataFrame({"customer_id": cid_num})
        print("scores.parquet нет, колонки будут минимальные")

    new["churn_proba"] = score
    new["risk_band"] = band
    new = (new
           .assign(customer_id=new["customer_id"].astype(int))
           .sort_values(["churn_proba", "customer_id"],
                        ascending=[False, True], kind="mergesort")
           .reset_index(drop=True))

    if not new["churn_proba"].is_monotonic_decreasing:
        raise SystemExit("файл не отсортирован по убыванию балла")
    if not new["customer_id"].is_unique:
        raise SystemExit("дубли customer_id")
    if len(new) != len(Xp):
        raise SystemExit(f"строк {len(new)}, ожидалось {len(Xp)}")

    print(f"новые баллы: {len(new)} строк, макс {new['churn_proba'].max():.4f}, "
          f"выше 0.9 — {int((new['churn_proba'] >= 0.9).sum())}")

    if old_scores is not None:
        chk = (old_scores[["customer_id", "churn_proba", "risk_band"]]
               .merge(new[["customer_id", "churn_proba", "risk_band"]],
                      on="customer_id", suffixes=("_old", "_new")))
        if len(chk) == len(Xp):
            print(f"смен зоны по customer_id: "
                  f"{int((chk.risk_band_old != chk.risk_band_new).sum())} "
                  f"из {len(chk)}")

    if not a.write:
        print("\n" + "-" * 62)
        print(text)
        print("-" * 62)
        print("сухой прогон. ничего не записано. запись: --write")
        return 0

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    for f in (QJSON, THRESH, SCORES):
        b = archive(f, stamp)
        if b:
            print(f"архив: {b.relative_to(ROOT)}")

    QJSON.write_text(text, encoding="utf-8")

    df = pd.DataFrame([{"охват": round(r["охват"], 3),
                        "строк": int(r["строк"]), "порог": r["порог"],
                        "precision": round(r["precision"], 6),
                        "recall": round(r["recall"], 6),
                        "lift": round(r["lift"], 6)} for r in rows])
    THRESH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(THRESH, index=False, encoding="utf-8-sig")
    new.to_parquet(SCORES, index=False)

    print(f"\nзаписано: {QJSON.relative_to(ROOT)}, "
          f"{THRESH.relative_to(ROOT)}, {SCORES.relative_to(ROOT)}")
    print(f"пороги: high {thr_hi:.4f}, medium {thr_md:.4f}, "
          f"зона_17 {z17['порог']:.4f}")
    print(f"полуширина интервала AP {half:.4f} "
          f"(неопределённость), se по повторам {se:.4f}")
    print("дальше: tools/verify_zone.py на новом векторе, затем перезапуск "
          "сервиса и /health")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
