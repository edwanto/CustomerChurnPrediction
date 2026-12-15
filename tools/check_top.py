# -*- coding: utf-8 -*-
"""Голова очереди: кто из клиентов с баллом ровно 1.0 действительно ушёл.

    python tools/check_top.py

ЗАЧЕМ
-----
check_plateau показал, что в scores.parquet максимальное плато (43 клиента)
лежит на балле 0.0 — это хвост, приоритизации не мешает. Но ровно 1.0
имеют 8 клиентов, и это РОВНО размер страницы очереди по умолчанию
(limit=8 в /customers). Весь первый экран — восемь неразличимых баллов,
отсортированных по возрастанию customer_id, то есть по величине, которая
о риске ничего не говорит.

Вопрос, на который отвечает скрипт: внутри этой восьмёрки ушедшие и
оставшиеся перемешаны или все восемь ушли?

    все восемь ушли        -> порядок внутри ступени ни на что не влияет,
                              достаточно назвать её одной группой;
    ушли не все            -> порядок важен, и сейчас он произволен:
                              нужен вторичный ключ сортировки.

МЕТКИ ЛЕЖАТ НЕ В ТОМ ФАЙЛЕ
--------------------------
В features_dedup.parquet колонки churn НЕТ — поэтому запрос вида
merge(..., features_dedup[['customer_id','churn']]) падает с KeyError.
Метка берётся из сырого Excel (лист с 'comm' в имени, колонки
CustomerID и Churn) — так же, как это делает label_map в make_artifacts.
Скрипт сам находит файл и печатает, откуда взял метку.

Чего скрипт не делает: ничего не пишет, не меняет scores.parquet.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"

TOL = 1e-12


def title(t: str) -> None:
    print("\n" + t)
    print("=" * len(t))


def find_labels(canon: pd.DataFrame) -> tuple[dict, str]:
    """id -> метка. Сначала ищем колонку в каноне, иначе в сыром Excel."""
    low = {str(c).lower(): c for c in canon.columns}
    if "churn" in low:
        col = low["churn"]
        ids = pd.to_numeric(canon["customer_id"], errors="raise").astype(int)
        print(f"метка найдена в features_dedup: колонка '{col}'")
        return dict(zip(ids.tolist(),
                        canon[col].astype(int).tolist())), "features_dedup"

    if not RAW.exists():
        print(f"нет папки {RAW}")
        return {}, ""

    for path in sorted(RAW.glob("*.xlsx")):
        try:
            sheets = pd.ExcelFile(path).sheet_names
        except Exception as exc:  # noqa: BLE001
            print(f"  не открылся {path.name}: {exc}")
            continue
        sheet = next((s for s in sheets if "comm" in s.lower()), None)
        if sheet is None:
            print(f"  {path.name}: листа с 'comm' нет, листы {sheets}")
            continue
        src = pd.read_excel(path, sheet_name=sheet)
        ci = next((c for c in src.columns
                   if str(c).lower() == "customerid"), None)
        cy = next((c for c in src.columns
                   if str(c).lower() == "churn"), None)
        if ci is None or cy is None:
            print(f"  {path.name}[{sheet}]: нет CustomerID/Churn, "
                  f"колонки {list(src.columns)}")
            continue
        src = src[[ci, cy]].dropna()
        src = src.assign(cid=pd.to_numeric(src[ci], errors="raise").astype(int))
        src = src.drop_duplicates("cid", keep="first")
        print(f"метка из {path.name} [{sheet}]: {len(src)} строк, "
              f"уходов {int(src[cy].sum())}")
        return dict(zip(src["cid"].tolist(),
                        src[cy].astype(int).tolist())), f"{path.name}[{sheet}]"

    return {}, ""


def main() -> int:
    title("блок 0. файлы и колонки")
    if not (PROC / "scores.parquet").exists():
        print("нет data/processed/scores.parquet")
        return 1

    sc = pd.read_parquet(PROC / "scores.parquet")
    can = pd.read_parquet(PROC / "features_dedup.parquet")
    print(f"scores.parquet:        {len(sc)} строк, {len(sc.columns)} колонок")
    print(f"  {list(sc.columns)}")
    print(f"features_dedup.parquet: {len(can)} строк, {len(can.columns)} колонок")
    print(f"  {list(can.columns)}")

    ids = pd.to_numeric(can["customer_id"], errors="raise").astype(int)
    ymap, src = find_labels(can)
    if not ymap:
        print("\nметку найти не удалось — дальше считать нечего")
        return 1

    cid = pd.to_numeric(sc["customer_id"], errors="raise").astype(int).to_numpy()
    proba = sc["churn_proba"].astype(float).to_numpy()
    if not np.all(np.isin(cid, ids.to_numpy())):
        print("ВНИМАНИЕ: в scores есть id, которых нет в каноне")
    y = np.array([ymap.get(int(c), -1) for c in cid], dtype=int)
    if (y < 0).any():
        print(f"ВНИМАНИЕ: нет метки для {int((y < 0).sum())} строк")

    # сортировка как в make_artifacts: балл вниз, при равенстве id вверх
    order = np.lexsort((cid, -proba))
    proba_s, cid_s, y_s = proba[order], cid[order], y[order]

    title("блок 1. голова очереди")
    n8 = 8
    tie8 = np.abs(proba_s - proba_s[0]) <= TOL
    tie8 = tie8 & (np.cumsum(tie8) <= tie8.sum())

    print(f"{'#':>3}{'customer_id':>13}{'балл':>12}{'уход':>6}")
    for i in range(min(20, len(proba_s))):
        print(f"{i + 1:>3}{cid_s[i]:>13}{proba_s[i]:>12.9f}{y_s[i]:>6}")

    top = np.flatnonzero(np.abs(proba_s - proba_s[0]) <= TOL)
    na = int(y_s[top].sum())
    nb = int(top.size)
    print(f"\nклиентов с баллом ровно {proba_s[0]:.6f}: {nb}")
    print(f"из них ушли: {na}")
    print(f"доля ухода в этой группе: {na / max(nb, 1):.4f} "
          f"(в базе {float((y >= 0).mean() * 0 + y[y >= 0].mean()):.4f})")
    print(f"порядок внутри группы задан customer_id по возрастанию: "
          f"{'да' if np.all(np.diff(cid_s[top]) > 0) else 'нет'}")

    title("блок 2. что это значит для первого экрана")
    print(f"страница по умолчанию (limit=8) содержит "
          f"{int(min(8, nb))} из {nb} клиентов этой ступени")
    if na == nb:
        print("ВСЕ ушли: порядок внутри ступени ни на что не влияет, "
              "нужно лишь назвать её одной группой")
    elif nb <= 8:
        print(f"ушли НЕ ВСЕ ({na} из {nb}): внутри ступени смешаны ушедшие "
              f"и оставшиеся — порядок важен, и сейчас он произволен")
    else:
        print(f"ступень больше экрана ({nb} > 8), ушли {na}: "
              f"кто попадёт в первые 8, решает customer_id")

    title("блок 3. цена произвольного порядка")
    k = 100
    prec = float(y_s[:k][y_s[:k] >= 0].sum()) / k
    print(f"precision в первых {k}: {prec:.4f} (ожидание в базе "
          f"{float(y[y >= 0].mean()):.4f})")

    half = max(1, nb // 2)
    if nb > 1:
        print(f"если внутри ступени из {nb} взять {half} произвольно: "
              f"ожидание ушедших {na * half / nb:.1f} из {half} "
              f"(разброс при nb={nb} — гипергеометрический)")

    title("блок 4. хвост: плато на 0.0")
    zero = np.abs(proba_s) <= TOL
    nz = int(zero.sum())
    yz = int(y_s[zero][y_s[zero] >= 0].sum())
    print(f"клиентов с баллом ровно 0.0: {nz} "
          f"({nz / len(proba_s):.1%} базы)")
    print(f"из них ушли: {yz} ({yz / max(nz, 1):.1%})")
    print("в хвосте склейка безвредна: приоритизация идёт сверху")

    print(f"\nметка: {src}")
    print("сухой прогон, ничего не записано")
    return 0


if __name__ == "__main__":
    sys.exit(main())
