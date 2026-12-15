# -*- coding: utf-8 -*-
"""Блочная копия: прямые пары customer_id / customer_id+1470.

    python tools/check_offset_pairs.py
    python tools/check_offset_pairs.py --offset 1470
    python tools/check_offset_pairs.py --folds 15

Откуда. check_block_offset.py нашёл 622 пары, различающиеся одним полем вне
ядра, и все — со смещением customer_id ровно 1470 (94.7 % пар). При этом
customer_id = 50000 + номер строки в Excel, размах 5629 при 5630 строках.
Значит скопирован блок строк со сдвигом 1470.

Метод через хеши ограничен: он видит только пары с различием РОВНО в одном
поле. Здесь проверка прямая, без перебора: для каждого customer_id ищем
customer_id + offset и сравниваем ВСЕ 37 признаков.

Что мерим:
  1. сколько пар (c, c+offset) существует;
  2. распределение числа различающихся полей: 0, 1, 2, 3 и больше;
  3. разбивка различий по полям — что именно сдвинуто;
  4. совпадение метки внутри пары;
  5. сколько строк входят в цепочки (c, c+1470, c+2940...) — через
     систему непересекающихся множеств;
  6. ГЛАВНОЕ: AP на 2006, если цепочку считать одной сущностью
     (GroupKFold), против обычного StratifiedKFold и эталона 0.8582.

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
OUT_CSV = ROOT / "docs" / "offset_pairs.csv"
OUT_FIELDS = ROOT / "docs" / "offset_fields.csv"

CORE_DROP = [
    "tenure", "tenure_is_null", "flag_tenure_new", "flag_tenure_loyal",
    "day_since_last_order", "order_amount_hike_fromlastyear" ,
    "order_amount_hike_fromlast_year",
    "order_count", "coupon_used", "hour_spend_on_app", "warehouse_to_home",
    "number_of_device_registered", "number_of_address", "cashback_amount",
]

NOT_FEATURES = {"customer_id", "churn", "churn_proba", "source_row_num"}

REFERENCE_AP = 0.8582
DEFAULT_OFFSET = 1470


def title(text: str) -> None:
    print("\n" + text)
    print("=" * len(text))


def load_canon_labels() -> pd.Series | None:
    """Метка для канона: в features_dedup колонки churn нет."""
    if not CANON.exists():
        return None
    canon = pd.read_parquet(CANON)
    canon["customer_id"] = canon["customer_id"].astype(str)
    if "churn" in canon.columns:
        return canon.set_index("customer_id")["churn"].astype(int)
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


def ap_stratified(X: pd.DataFrame, y: np.ndarray, folds: int) -> float:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    k = max(2, min(folds, int(y.sum()), len(y) - int(y.sum())))
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
    proba = cross_val_predict(HistGradientBoostingClassifier(random_state=0),
                              X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    return float(average_precision_score(y, proba))


def ap_grouped(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
               folds: int) -> float:
    """AP при GroupKFold: одна цепочка копий не может попасть в оба фолда."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import GroupKFold, cross_val_predict

    n_groups = len(np.unique(groups))
    k = max(2, min(folds, n_groups))
    cv = GroupKFold(n_splits=k)
    proba = cross_val_predict(HistGradientBoostingClassifier(random_state=0),
                              X, y, cv=cv, groups=groups,
                              method="predict_proba", n_jobs=1)[:, 1]
    return float(average_precision_score(y, proba))


class UnionFind:
    """Цепочки c, c+offset, c+2*offset... как одна сущность."""

    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def find(self, x: int) -> int:
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # сжатие путей
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offset", type=int, default=DEFAULT_OFFSET)
    parser.add_argument("--folds", type=int, default=15)
    parser.add_argument("--show", type=int, default=6, help="примеров пар")
    args = parser.parse_args()

    if not FULL.exists():
        raise SystemExit(f"НЕТ ФАЙЛА: {FULL}\n"
                         f"  сначала: python tools/export_full_features.py")

    df = pd.read_parquet(FULL)
    df["customer_id"] = df["customer_id"].astype(str)
    y_all = df["churn"].astype(int).to_numpy()
    feats = [c for c in df.columns if c not in NOT_FEATURES]
    n = len(df)

    cid_num = pd.to_numeric(df["customer_id"], errors="coerce")
    if cid_num.isna().any():
        raise SystemExit("есть нечисловые customer_id — смещение не применить")

    print(f"файл: {FULL.name}, {n} строк, признаков {len(feats)}")
    print(f"смещение: {args.offset}")
    print(f"customer_id: {int(cid_num.min())}..{int(cid_num.max())}")
    print(f"проверка customer_id - 50000: "
          f"мин {int(cid_num.min()) - 50000}, макс {int(cid_num.max()) - 50000}, "
          f"строк {n} (в источнике 5630)")

    pos_of = {int(c): i for i, c in enumerate(cid_num.to_numpy())}

    # ------------------------------------------------------- 1. пары
    title(f"1. пары customer_id и customer_id+{args.offset}")
    pairs = []
    for c, i in pos_of.items():
        j = pos_of.get(c + args.offset)
        if j is not None:
            pairs.append((i, j))
    print(f"пар найдено: {len(pairs)}")
    if not pairs:
        print("  пар нет — смещение не подтверждается")
        return 0

    # ------------------------------------- 2. сколько полей различается
    title("2. сколько признаков различается внутри пары")
    n_diff_list = []
    label_same = 0
    rows = []
    field_count: dict[str, int] = {}

    for i, j in pairs:
        a = df.iloc[i]
        b = df.iloc[j]
        diff_fields = [c for c in feats if str(a[c]) != str(b[c])]
        n_diff_list.append(len(diff_fields))
        for c in diff_fields:
            field_count[c] = field_count.get(c, 0) + 1
        same = int(y_all[i] == y_all[j])
        label_same += same
        rows.append({"cid_a": int(cid_num.iloc[i]),
                     "cid_b": int(cid_num.iloc[j]),
                     "n_diff": len(diff_fields),
                     "fields": ",".join(diff_fields),
                     "label_same": same,
                     "churn_a": int(y_all[i]), "churn_b": int(y_all[j])})

    nd = np.array(n_diff_list)
    print(f"{'различий':>10}{'пар':>8}{'доля':>8}")
    for k in range(0, min(int(nd.max()), 6) + 1):
        cnt = int((nd == k).sum())
        if cnt:
            print(f"{k:>10}{cnt:>8}{cnt / len(nd):>8.1%}")
    if nd.max() > 6:
        print(f"{'>6':>10}{int((nd > 6).sum()):>8}")
    print(f"\nмедиана различий: {float(np.median(nd)):.1f}, "
          f"среднее {nd.mean():.2f}, максимум {int(nd.max())}")
    print(f"пар с 0 различий (полная копия): {int((nd == 0).sum())}")
    print(f"пар с 1 различием:              {int((nd == 1).sum())}")
    print(f"пар с 2 различиями:             {int((nd == 2).sum())}")

    print(f"\nметка совпадает в {label_same} парах из {len(pairs)} "
          f"({label_same / len(pairs):.4f})")

    # ------------------------------------------- 3. какие поля различаются
    title("3. какие поля различаются чаще всего")
    print(f"{'поле':<40}{'пар':>8}{'доля':>8}   вне ядра")
    for c, cnt in sorted(field_count.items(), key=lambda kv: -kv[1]):
        mark = "да" if c in CORE_DROP else "—"
        print(f"  {c:<38}{cnt:>8}{cnt / len(pairs):>8.1%}   {mark}")

    # ---------------------------------------------- 4. примеры
    title(f"4. примеры пар (до {args.show})")
    for r in rows[:args.show]:
        print(f"\n  {r['cid_a']} ↔ {r['cid_b']}: различий {r['n_diff']}, "
              f"метки {r['churn_a']}/{r['churn_b']}")
        if r["fields"]:
            print(f"    различаются: {r['fields']}")

    # ------------------------------------ 5. цепочки как одна сущность
    title("5. цепочки копий")
    uf = UnionFind()
    for c in pos_of:
        uf.find(c)
    for i, j in pairs:
        uf.union(int(cid_num.iloc[i]), int(cid_num.iloc[j]))

    roots = np.array([uf.find(int(c)) for c in cid_num.to_numpy()])
    sizes = pd.Series(roots).value_counts()
    print(f"цепочек всего: {len(sizes)}")
    print(f"из них длиннее 1 (есть копия): {int((sizes > 1).sum())}")
    print(f"максимальная цепочка: {int(sizes.max())}")
    print(f"строк в цепочках длиннее 1: "
          f"{int(sizes[sizes > 1].sum())} ({sizes[sizes > 1].sum() / n:.1%})")

    # ------------------------------------------------- 6. главное: AP
    title("6. ГЛАВНОЕ: AP, если цепочку считать одной сущностью")
    y_canon = load_canon_labels()
    if y_canon is None or not CANON.exists():
        print("  канона или метки нет — оценка пропущена")
        ap_a, ap_b = float("nan"), float("nan")
        n_paired_canon = 0
    else:
        canon = pd.read_parquet(CANON)
        canon["customer_id"] = canon["customer_id"].astype(str)
        c_feats = [c for c in canon.columns if c not in NOT_FEATURES]
        yc = y_canon.loc[canon["customer_id"]].astype(int).to_numpy()

        chain = pd.Series(roots, index=cid_num.astype(int))
        cid_int = pd.to_numeric(canon["customer_id"], errors="coerce").astype(int)
        groups = chain.loc[cid_int].to_numpy()

        n_paired_canon = int((pd.Series(groups).value_counts() > 1).sum())
        print(f"  строк в каноне: {len(canon)}")
        print(f"  из них в цепочке с копией: "
              f"{int((pd.Series(groups).map(pd.Series(groups).value_counts()) > 1).sum())}")
        print(f"  цепочек, представленных в каноне более одной строкой: "
              f"{n_paired_canon}")

        print("\n  считаю обычный StratifiedKFold...")
        ap_a = ap_stratified(canon[c_feats], yc, args.folds)
        print(f"    AP {ap_a:.4f}")

        print("  считаю GroupKFold по цепочкам...")
        ap_b = ap_grouped(canon[c_feats], yc, groups, args.folds)
        print(f"    AP {ap_b:.4f}")

        print(f"\n  эталон (quality.json):            {REFERENCE_AP:.4f}")
        print(f"  StratifiedKFold сегодня:          {ap_a:.4f} "
              f"({ap_a - REFERENCE_AP:+.4f})")
        print(f"  GroupKFold по цепочкам:           {ap_b:.4f} "
              f"({ap_b - REFERENCE_AP:+.4f})")
        print(f"  разница GroupKFold - Stratified:  {ap_b - ap_a:+.4f}")

    # --------------------------------------------------------- 7. итог
    title("7. итог")
    print(f"пар (c, c+{args.offset}):              {len(pairs)}")
    print(f"полных копий (0 различий):          {int((nd == 0).sum())}")
    print(f"копий с различием в одном поле:     {int((nd == 1).sum())}")
    print(f"метка совпадает:                    "
          f"{label_same}/{len(pairs)} ({label_same / len(pairs):.1%})")
    print(f"строк в цепочках с копией:          "
          f"{int(sizes[sizes > 1].sum())} ({sizes[sizes > 1].sum() / n:.1%})")
    print()
    if (nd == 0).sum() > 0:
        print(f"ЕСТЬ {int((nd == 0).sum())} ПОЛНЫХ КОПИЙ по всем 37 признакам —")
        print("  это дефект данных, и он прямо влияет на оценку.")
    else:
        print("полных копий по всем 37 признакам нет; копии различаются")
        print("признаками, значит модель может их различать.")

    if not np.isnan(ap_b):
        drop = ap_b - REFERENCE_AP
        print()
        if drop < -0.02:
            print("GroupKFold ДАЁТ НИЖЕ: остаточная утечка через копии реальна,")
            print(f"  {drop:+.4f} к эталону. Оценку надо приводить")
            print("  с этой оговоркой или перейти на GroupKFold.")
        elif drop > 0.02:
            print("GroupKFold даёт ВЫШЕ — при 15 фолдах и малых группах")
            print("  оценка шумная; смотреть как порядок величины, не точно.")
        else:
            print("GroupKFold близок к эталону: копии есть, но на AP")
            print("  заметно не влияют — модель различает их по признакам.")

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    pd.DataFrame([{"field": k, "pairs": v} for k, v in field_count.items()]) \
        .to_csv(OUT_FIELDS, index=False, encoding="utf-8-sig")
    print(f"\nзаписано: {OUT_CSV.relative_to(ROOT)}")
    print(f"          {OUT_FIELDS.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
