# -*- coding: utf-8 -*-
"""Устойчивость к правилу схлопывания близнецов.

    python tools/check_dedup_stability.py              # 20 розыгрышей
    python tools/check_dedup_stability.py --draws 50   # больше розыгрышей
    python tools/check_dedup_stability.py --seeds 10   # больше CV-seed'ов

Читает data/processed/features_full.parquet (5074 x 39: customer_id, 37
признаков, churn). Метка берётся из колонки churn, иначе из data/raw/*.xlsx.

Почему нужен source_row_num. Порядок строк в features.customer_features
задаётся SELECT без ORDER BY, поэтому позиция строки в файле НЕ равна
номеру строки в Excel. Канонический features_dedup собран правилом
min(source_row_num) — это доказано сверкой 2006 из 2006. Значит min и max
надо считать по source_row_num из cleaned.customers, а не по позиции,
иначе получится произвольный розыгрыш под видом канона.

Что мерим:
  1. группы по ядру CORE: сколько, кратность, максимум, одиночки;
  2. в скольких группах метка расходится и сколько строк это затрагивает;
  3. правило min(source_row_num) — сверка с каноном, должно быть 2006 из 2006;
  4. две крайние точки: min и max по source_row_num;
  5. N розыгрышей случайного представителя → разброс AP;
  6. разброс от смены CV-seed на каноне — для сравнения.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROC = ROOT / "data" / "processed"
FULL = PROC / "features_full.parquet"
CANON = PROC / "features_dedup.parquet"
OUT_CSV = ROOT / "docs" / "dedup_stability.csv"

CORE_DROP = [
    "tenure", "tenure_is_null", "flag_tenure_new", "flag_tenure_loyal",
    "day_since_last_order", "order_amount_hike_fromlast_year",
    "order_count", "coupon_used", "hour_spend_on_app", "warehouse_to_home",
    "number_of_device_registered", "number_of_address", "cashback_amount",
]

EXPECTED_FULL = 5074
EXPECTED_POS = 841
EXPECTED_PROFILES = 2006
EXPECTED_SINGLES = 771
REFERENCE_AP = 0.8582

# всё, что не является признаком модели
NOT_FEATURES = {
    "customer_id", "churn", "churn_proba",
    "source_row_num", "_k", "_key", "_group", "_rank", "_size",
}


# --------------------------------------------------------------- утилиты
def feature_cols(df: pd.DataFrame) -> list[str]:
    """37 признаков: без идентификатора, метки, номера строки и служебных."""
    return [c for c in df.columns if c not in NOT_FEATURES]


def core_cols(cols: list[str]) -> list[str]:
    return [c for c in cols if c not in CORE_DROP]


def core_key(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    return df[cols].astype(str).agg("|".join, axis=1)


def load_labels_from_excel(df: pd.DataFrame) -> pd.Series:
    """Метка по customer_id из сырого Excel. Ключ приводится к строке с двух сторон."""
    ids = df["customer_id"].astype(str)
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
        src = src.dropna(subset=["cid", "y"])
        # ВАЖНО: Excel даёт CustomerID числом, parquet — строкой; приводим обе стороны
        src["cid"] = src["cid"].astype(str).str.strip()
        src = src.drop_duplicates("cid", keep="first")

        base = pd.DataFrame({"cid": ids})
        m = base.merge(src, on="cid", how="left")
        print(f"метка из {path.name} [{sheet}], "
              f"не найдено для {int(m['y'].isna().sum())}")
        return m["y"].astype("float64")
    raise SystemExit("метки нет ни в файле, ни в data/raw/*.xlsx")


def load_source_rows() -> pd.Series | None:
    """source_row_num по customer_id из cleaned.customers. None, если базы нет."""
    try:
        from sqlalchemy import text
        from src.utils.db import get_engine
        eng = get_engine()
        with eng.connect() as conn:
            df = pd.read_sql(
                text("select customer_id, source_row_num from cleaned.customers"),
                conn)
        df["customer_id"] = df["customer_id"].astype(str)
        s = df.set_index("customer_id")["source_row_num"]
        print(f"source_row_num: из cleaned.customers, {len(s)} строк")
        return s
    except Exception as exc:  # noqa: BLE001
        print(f"source_row_num: база недоступна ({str(exc)[:70]})")
        return None


def oof_ap(X: pd.DataFrame, y: np.ndarray, seed: int, folds: int = 15) -> float:
    """AP на склеенных внефолдовых баллах — тот же estimator, что дал 0.8582."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    proba = cross_val_predict(HistGradientBoostingClassifier(random_state=0),
                              X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    return float(average_precision_score(y, proba))


def pick_one(keys: pd.Series, rank: pd.Series, rule: str,
             rng: np.random.Generator | None = None) -> np.ndarray:
    """По одному представителю на группу.

    rule: 'min' | 'max' — по rank; 'random' — розыгрыш.
    Возвращает индексы в порядке исходного датафрейма.
    """
    if rule == "random":
        if rng is None:
            raise ValueError("для rule='random' нужен rng")
        values = rng.random(len(keys))
    else:
        values = rank.to_numpy(dtype="float64")

    tmp = pd.DataFrame({"g": keys.to_numpy(), "r": values})
    tmp = tmp.sort_values(["g", "r"], kind="mergesort")
    grouped = tmp.groupby("g", sort=False)
    chosen = grouped.head(1) if rule in ("min", "random") else grouped.tail(1)
    return np.sort(chosen.index.to_numpy())


# ------------------------------------------------------------------- прогон
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=20, help="розыгрышей")
    parser.add_argument("--seeds", type=int, default=5, help="CV-seed'ов")
    parser.add_argument("--folds", type=int, default=15, help="фолдов")
    args = parser.parse_args()

    if not FULL.exists():
        raise SystemExit(f"НЕТ ФАЙЛА: {FULL}\n"
                         f"  сначала: python tools/export_full_features.py")

    print(f"файл: {FULL.name}")
    full = pd.read_parquet(FULL)
    print(f"  {full.shape[0]} строк × {full.shape[1]} колонок")

    # ------------------------------------------------------------ метка
    if "churn" in full.columns and full["churn"].notna().all():
        y_full = full["churn"].astype("float64")
        print("метка: колонка churn в файле")
    elif "churn" in full.columns:
        print(f"  в churn есть пропуски ({int(full['churn'].isna().sum())}) — "
              f"беру из raw")
        y_full = load_labels_from_excel(full)
    else:
        y_full = load_labels_from_excel(full)

    full["customer_id"] = full["customer_id"].astype(str)
    ok = y_full.notna() & full["churn"].notna() if "churn" in full else y_full.notna()
    if not ok.all():
        print(f"  отбрасываю {int((~ok).sum())} строк без метки")
        full = full.loc[ok].reset_index(drop=True)
        y_full = y_full.loc[ok].reset_index(drop=True)

    n_rows, n_pos = len(full), int(y_full.sum())
    print(f"строк: {n_rows}  "
          f"{'OK' if n_rows == EXPECTED_FULL else f'ЖДЁМ {EXPECTED_FULL}'}")
    print(f"уходов: {n_pos} ({n_pos / n_rows:.4f})  "
          f"{'OK' if n_pos == EXPECTED_POS else f'ЖДЁМ {EXPECTED_POS}'}")

    # ВАЖНО: признаки берём ДО добавления служебных колонок
    feats37 = feature_cols(full)
    print(f"признаков: {len(feats37)}  "
          f"{'OK' if len(feats37) == 37 else 'НЕ 37 — проверить'}")

    # ------------------------------------------- номер строки в Excel
    print()
    src_map = load_source_rows()
    if src_map is not None:
        rank = full["customer_id"].map(src_map)
        n_no_rank = int(rank.isna().sum())
        print(f"  сопоставлено source_row_num: {n_rows - n_no_rank} из {n_rows}")
        if n_no_rank:
            print(f"  ВНИМАНИЕ: без source_row_num {n_no_rank} строк — "
                  f"для них беру позицию в файле")
            fallback = pd.Series(np.arange(n_rows, dtype=float))
            rank = rank.where(rank.notna(), fallback)
        rank_source = "source_row_num"
    else:
        rank = pd.Series(np.arange(n_rows, dtype=float))
        rank_source = "позиция в файле (НЕ source_row_num)"
        print("  ВНИМАНИЕ: min/max считаются по позиции в файле;")
        print("  сверить с каноном нельзя — выбор произволен, см. итог")
    print(f"  основание для min/max: {rank_source}")

    # ------------------------------------------------- группы близнецов
    print("\n" + "=" * 70)
    print("группы по ядру CORE")
    print("=" * 70)
    core = core_cols(feats37)
    print(f"признаков в ядре: {len(core)}  "
          f"{'OK' if len(core) == 24 else 'ЖДЁМ 24'}")
    keys = core_key(full, core)
    n_groups = int(keys.nunique())
    print(f"групп: {n_groups}  "
          f"{'OK' if n_groups == EXPECTED_PROFILES else f'ЖДЁМ {EXPECTED_PROFILES}'}")
    sizes = keys.value_counts()
    n_singles = int((sizes == 1).sum())
    print(f"кратность: {n_rows / n_groups:.2f} в среднем, "
          f"макс {int(sizes.max())}, одиночек {n_singles}")
    if n_singles != EXPECTED_SINGLES:
        print(f"  ВНИМАНИЕ: одиночек {n_singles}, ожидалось {EXPECTED_SINGLES}")

    # ------------------------------------ расходятся ли метки в группах
    print("\n" + "=" * 70)
    print("расхождение меток внутри групп")
    print("=" * 70)
    per_group = pd.DataFrame({"g": keys.to_numpy(), "y": y_full.to_numpy()})
    nun = per_group.groupby("g")["y"].nunique()
    gsizes = per_group.groupby("g")["y"].size()
    multi = gsizes[gsizes > 1]
    disc = nun[nun > 1]
    n_multi, n_disc = len(multi), len(disc)

    print(f"групп с близнецами: {n_multi}")
    print(f"из них метка расходится: {n_disc}")
    if n_multi:
        print(f"доля: {n_disc / n_multi:.4f}")
    if n_disc:
        n_affected = int(gsizes[disc.index].sum())
        print(f"строк в этих группах: {n_affected} "
              f"({n_affected / n_rows:.4f} от всех)")
        print("  у них итоговая метка зависит от правила схлопывания")
    else:
        n_affected = 0
        print("  расхождений нет — выбор представителя метку не меняет")

    # -------------------------------------------------- детерминированные
    print("\n" + "=" * 70)
    print("детерминированные правила: две крайние точки")
    print("=" * 70)
    y_int = y_full.astype(int).to_numpy()
    aps_rules = {}
    ids_rules = {}
    for rule in ("min", "max"):
        idx = pick_one(keys, rank, rule)
        ids_rules[rule] = set(full.loc[idx, "customer_id"])
        ap = oof_ap(full.loc[idx, feats37], y_int[idx], seed=0, folds=args.folds)
        aps_rules[rule] = ap
        print(f"  {rule}({rank_source}): {len(idx)} профилей, AP {ap:.4f}")
    print(f"  разница max - min: {aps_rules['max'] - aps_rules['min']:+.4f}")
    print(f"  профилей различается: "
          f"{len(ids_rules['min'] ^ ids_rules['max'])} из {n_groups}")

    # ---------------------------------------------------------- контроль
    print("\n" + "=" * 70)
    print("контроль: AP канонического файла")
    print("=" * 70)
    ap_canon = None
    canon = None
    y_canon = None
    if not CANON.exists():
        print(f"  {CANON.name} нет — пропущено")
    else:
        canon = pd.read_parquet(CANON)
        canon["customer_id"] = canon["customer_id"].astype(str)
        y_canon = (canon["churn"].astype("float64")
                   if "churn" in canon.columns else load_labels_from_excel(canon))
        ap_canon = oof_ap(canon[feature_cols(canon)],
                          y_canon.astype(int).to_numpy(), seed=0, folds=args.folds)
        delta = ap_canon - REFERENCE_AP
        print(f"  AP {ap_canon:.4f}, эталон {REFERENCE_AP:.4f} ({delta:+.4f})")
        print("  сходится с эталоном" if abs(delta) < 0.005
              else "  ВНИМАНИЕ: расходится с эталоном больше 0.005")

        # главная сверка правила: min(source_row_num) должен дать канон
        canon_ids = set(canon["customer_id"])
        for rule in ("min", "max"):
            common = len(ids_rules[rule] & canon_ids)
            mark = "  ← ЭТО ОНО" if common == len(canon_ids) else ""
            print(f"  {rule}({rank_source}) против канона: "
                  f"совпало {common} из {len(canon_ids)}{mark}")
        if len(ids_rules["min"] & canon_ids) != len(canon_ids) and \
                len(ids_rules["max"] & canon_ids) != len(canon_ids):
            print("  НИ ОДНО правило не воспроизводит канон:")
            print("  значит основание для выбора неверно, и AP min/max —")
            print("  произвольные розыгрыши, а не крайние точки. Сверить")
            print("  source_row_num с тем, что было при сборке features_dedup.")

    # ----------------------------------------------------------- розыгрыши
    print("\n" + "=" * 70)
    print(f"розыгрыши: {args.draws} раз по случайному представителю")
    print("=" * 70)
    rng = np.random.default_rng(2026)
    aps = []
    for i in range(args.draws):
        idx = pick_one(keys, rank, "random", rng)
        val = oof_ap(full.loc[idx, feats37], y_int[idx], seed=0, folds=args.folds)
        aps.append(val)
        print(f"  {i + 1:>2}/{args.draws}  AP {val:.4f}  ({len(idx)} профилей)")
    aps = np.array(aps)
    sd_draw = float(aps.std(ddof=1))
    print(f"\n  среднее {aps.mean():.4f}, std {sd_draw:.4f}, "
          f"мин {aps.min():.4f}, макс {aps.max():.4f}, "
          f"размах {aps.max() - aps.min():.4f}")
    if ap_canon is not None:
        rank_pos = int((aps >= ap_canon).sum())
        share = rank_pos / args.draws
        print(f"  розыгрышей не ниже канона: {rank_pos} из {args.draws} "
              f"({share:.0%})")
        if share < 0.10:
            print("  канон на верхнем краю: правило min(row_num) даёт выигрыш")
        elif share > 0.90:
            print("  канон на нижнем краю: правило min(row_num) неудачно")
        else:
            print("  канон внутри распределения: правило не даёт ни выигрыша,"
                  " ни потерь")

    # -------------------------------------------------- шум разбиения
    print("\n" + "=" * 70)
    print(f"шум разбиения: {args.seeds} разных CV-seed на каноническом файле")
    print("=" * 70)
    seeds_arr = None
    if canon is not None:
        seeds_ap = []
        for s in range(args.seeds):
            v = oof_ap(canon[feature_cols(canon)],
                       y_canon.astype(int).to_numpy(), seed=s, folds=args.folds)
            seeds_ap.append(v)
            print(f"  seed {s}  AP {v:.4f}")
        seeds_arr = np.array(seeds_ap)
        print(f"\n  среднее {seeds_arr.mean():.4f}, "
              f"std {seeds_arr.std(ddof=1):.4f}, "
              f"размах {seeds_arr.max() - seeds_arr.min():.4f}")
    else:
        print("  пропущено: канона нет")

    # ------------------------------------------------------------- итог
    print("\n" + "=" * 70)
    print("итог")
    print("=" * 70)
    print(f"std от правила схлопывания: {sd_draw:.4f}")
    if seeds_arr is not None:
        sd_seed = float(seeds_arr.std(ddof=1))
        print(f"std от CV-seed:             {sd_seed:.4f}")
    else:
        sd_seed = float("nan")
        print("std от CV-seed:             —")
    print(f"max - min по правилам:      {aps_rules['max'] - aps_rules['min']:+.4f}")
    print()
    if n_disc == 0:
        print("метки в группах не расходятся → выбор представителя метку не меняет;")
        print("всё, что ниже, — эффект сдвига счётчиков, а не подмены метки.")
    else:
        print(f"метки расходятся в {n_disc} группах ({n_affected} строк) —")
        print("часть итоговых меток зависит от правила, это надо назвать.")
    print()
    if np.isnan(sd_seed):
        print("сравнить с шумом разбиения не с чем.")
    elif sd_draw <= sd_seed * 1.5:
        print(f"правило добавляет разброса не больше, чем смена разбиения")
        print(f"({sd_draw:.4f} против {sd_seed:.4f}) → 0.8582 к правилу устойчив.")
    else:
        print(f"правило добавляет разброса БОЛЬШЕ, чем смена разбиения")
        print(f"({sd_draw:.4f} против {sd_seed:.4f}) → в документ идёт оговорка:")
        print("0.8582 привязан к правилу min(source_row_num).")

    out = pd.DataFrame({"draw_ap": aps})
    if seeds_arr is not None:
        out["seed_ap"] = pd.Series(seeds_arr)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nзаписано: {OUT_CSV.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
