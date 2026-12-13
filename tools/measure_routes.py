# -*- coding: utf-8 -*-
"""Замер: что реально отдают маршруты при едином пороге 1/3.

    python measure_routes.py

Считает тем же кодом, что и сервис (src.api.service), поэтому числа
обязаны совпасть с ответами API, а не быть «похожими».

Печатает:
  1. сколько строк отмечает каждый путь при пороге 1/3;
  2. пересечение и расхождение решений;
  3. сколько баллов выше 0.9 у каждого пути;
  4. среднее |артефакт − внефолдовый|;
  5. precision и recall каждого пути на 2006 профилях;
  6. счётчики при старых порогах — чтобы увидеть, откуда в отчёте
     взялись 367 / 602 / 287 / 260 / 54.

Ничего не пишет на диск и не меняет файлы.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

try:
    from src.api import service as S
except Exception as exc:  # noqa: BLE001
    print(f"НЕ УДАЛОСЬ ИМПОРТИРОВАТЬ src.api.service: {exc}")
    raise SystemExit(1)

THRESHOLD = float(S.THRESHOLD)
FEATS = list(S.get_features())
print(f"порог: {THRESHOLD:.9f}")
print(f"признаков: {len(FEATS)}")

# ---------------------------------------------------------------- 1. данные
try:
    scores = S.get_oof_scores()
except Exception as exc:  # noqa: BLE001
    print(f"НЕ УДАЛОСЬ ПРОЧИТАТЬ ВИТРИНУ БАЛЛОВ: {exc}")
    print("проверь, что docker compose up -d и база отвечает")
    raise SystemExit(1)

print(f"\nколонки oof: {list(scores.columns)}")
print(f"строк в oof: {len(scores)}")

CAND = ("churn_proba", "churn_probability", "score", "proba", "p_churn")
scol = next((c for c in CAND if c in scores.columns), None)
if scol is None:
    print("КОЛОНКА БАЛЛА НЕ НАЙДЕНА — смотри список колонок выше")
    raise SystemExit(1)
print(f"колонка балла: {scol}")

X, y = S._load_data()
X = X.copy()
X["customer_id"] = X["customer_id"].astype(int)

ids = scores["customer_id"].astype(int).to_numpy()

# признаки: первая строка на customer_id, как в правиле выбора представителя
uniq = X.drop_duplicates("customer_id").set_index("customer_id")
missing = [i for i in ids if i not in uniq.index]
if missing:
    print(f"\nВНИМАНИЕ: {len(missing)} id из витрины нет в признаках, "
          f"первые: {missing[:5]}")

Xm = uniq.reindex(ids)[FEATS].astype(float)

lab = pd.DataFrame({"customer_id": X["customer_id"].to_numpy(),
                    "y": np.asarray(y).ravel()})
lab = lab.drop_duplicates("customer_id").set_index("customer_id")
yv = lab.reindex(ids)["y"].to_numpy(dtype=float)

ok = ~np.isnan(yv)
if not ok.all():
    print(f"ВНИМАНИЕ: {int((~ok).sum())} строк без метки — исключены")
    ids, Xm, yv = ids[ok], Xm[ok], yv[ok]
    scores = scores.loc[ok].reset_index(drop=True)

print(f"строк с меткой: {len(yv)}   уходов: {int(yv.sum())}")

# ------------------------------------------------------------- 2. два балла
model = S.get_model()
art = model.predict_proba(Xm)[:, 1]
oof = scores[scol].to_numpy(dtype=float)

print(f"\nкласс модели: {type(model).__name__}")
print(f"версия: {S.model_version()}")


def stats(name: str, p: np.ndarray) -> dict:
    dec = p >= THRESHOLD
    n = int(dec.sum())
    tp = int(((dec) & (yv == 1)).sum())
    fp = n - tp
    fn = int(((~dec) & (yv == 1)).sum())
    prec = tp / n if n else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    print(f"  {name:6s} отмечено {n:5d}  TP {tp:4d}  FP {fp:4d}  "
          f"FN {fn:4d}  precision {prec:.4f}  recall {rec:.4f}")
    return {"n": n, "tp": tp, "fp": fp, "fn": fn,
            "prec": prec, "rec": rec}


print(f"\n=== решения при пороге {THRESHOLD:.6f} ===")
a = stats("art", art)
o = stats("oof", oof)

da = art >= THRESHOLD
do = oof >= THRESHOLD
both = int((da & do).sum())
only_art = int((da & ~do).sum())
only_oof = int((~da & do).sum())
diff = only_art + only_oof
print(f"\n  совпадают: {both}")
print(f"  только art: {only_art}")
print(f"  только oof: {only_oof}")
print(f"  всего противоположных: {diff} ({diff / len(yv) * 100:.1f} %)")

# --------------------------------------------------------------- 3. хвосты
print("\n=== баллы выше 0.9 ===")
print(f"  art: {int((art > 0.9).sum())}")
print(f"  oof: {int((oof > 0.9).sum())}")

print("\n=== расхождение баллов ===")
d = np.abs(art - oof)
print(f"  среднее |art − oof|: {d.mean():.4f}")
print(f"  медиана:             {np.median(d):.4f}")
print(f"  максимум:            {d.max():.4f}")
print(f"  art выше oof:        {int((art > oof).sum())}")
print(f"  oof выше art:        {int((oof > art).sum())}")

# ------------------------------------------- 4. откуда старые числа отчёта
print("\n=== счётчики при разных порогах (для сверки с отчётом) ===")
print(f"  {'порог':>8s}  {'art':>6s}  {'oof':>6s}")
for t in (0.0413, 0.1481, 0.3333333, 0.3623, 0.6926, 0.8321, 0.9):
    print(f"  {t:8.4f}  {int((art >= t).sum()):6d}  {int((oof >= t).sum()):6d}")

# --------------------------------------------------- 5. требование задания
print("\n=== требование Precision ≥ 0.70 и Recall ≥ 0.65 ===")
for name, s in (("art", a), ("oof", o)):
    ok_prec = s["prec"] >= 0.70
    ok_rec = s["rec"] >= 0.65
    mark = "ВЫПОЛНЕНО" if (ok_prec and ok_rec) else "НЕ ВЫПОЛНЕНО"
    print(f"  {name:4s} precision {s['prec']:.4f} {'ok' if ok_prec else 'НЕТ':4s}"
          f"  recall {s['rec']:.4f} {'ok' if ok_rec else 'НЕТ':4s}  -> {mark}")

print("\nГотово. Числа выше — то, что надо вписать в docs/report.md.")
