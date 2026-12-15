# -*- coding: utf-8 -*-
"""Рисунок EDA для раздела 4 отчёта.

    python tools/make_eda.py

Читает data/processed/features_full.parquet и рисует две панели:
  1. распределение tenure по группам ухода и не-ухода;
  2. доля ухода при наличии и отсутствии жалобы.

Пишет docs/fig_eda.png в палитре шаблона. Данные только читает.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FULL = ROOT / "data" / "processed" / "features_full.parquet"
OUT = ROOT / "docs" / "fig_eda.png"

BACKGROUND = "#FFFFFF"
ACCENT = "#2E7D5B"
TEXT = "#1F2A26"
MUTED = "#9CB8AD"
GRID = "#D8E6DE"


def main() -> int:
    plt.rcParams.update({
        "font.family": "Calibri",
        "font.size": 13,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "axes.edgecolor": GRID,
        "figure.facecolor": BACKGROUND,
        "axes.facecolor": BACKGROUND,
        "savefig.facecolor": BACKGROUND,
    })

    if not FULL.exists():
        raise SystemExit(f"НЕТ ФАЙЛА: {FULL}")

    df = pd.read_parquet(FULL)
    y = df["churn"].astype(int)
    tenure = pd.to_numeric(df["tenure"], errors="coerce")
    complain = pd.to_numeric(df["complain"], errors="coerce").fillna(0).astype(int)

    n_all = len(df)
    churn_all = int(y.sum())
    share_all = float(y.mean())

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.5, 6.0), dpi=190,
        gridspec_kw={"width_ratios": [1.3, 1.0], "wspace": 0.26},
    )

    # --- панель 1: распределение tenure
    t1 = tenure[y == 1].dropna()
    t0 = tenure[y == 0].dropna()
    hi = float(np.nanpercentile(tenure.dropna(), 99))
    bins = np.linspace(0.0, hi, 28)

    ax1.hist(t0, bins=bins, density=True, color=MUTED, alpha=0.55,
             edgecolor=BACKGROUND, linewidth=0.7,
             label=f"не уходят  (n = {len(t0)})")
    ax1.hist(t1, bins=bins, density=True, color=ACCENT, alpha=0.85,
             edgecolor=BACKGROUND, linewidth=0.7,
             label=f"уходят  (n = {len(t1)})")

    m0, m1 = float(t0.mean()), float(t1.mean())
    ax1.set_title(f"Срок обслуживания: {m1:.1f} против {m0:.1f}",
                  fontsize=17, weight="bold", pad=14, loc="left")
    ax1.set_xlabel("tenure")
    ax1.set_ylabel("плотность")
    ax1.legend(frameon=False, loc="upper right", fontsize=12)
    ax1.text(0.98, 0.72, f"разница {m1 - m0:+.2f}",
             transform=ax1.transAxes, ha="right", va="top",
             fontsize=12, color=ACCENT, weight="bold")

    # --- панель 2: жалоба
    p0 = float(y[complain == 0].mean())
    p1 = float(y[complain == 1].mean())
    n0 = int((complain == 0).sum())
    n1 = int((complain == 1).sum())

    labels = ["Без жалобы", "Есть жалоба"]
    bars = ax2.bar(labels, [p0, p1], width=0.52,
                   color=[MUTED, ACCENT], edgecolor=BACKGROUND, linewidth=1.2)

    for rect, v, n in zip(bars, [p0, p1], [n0, n1]):
        cx = rect.get_x() + rect.get_width() / 2.0
        ax2.text(cx, v + max(p0, p1) * 0.035, f"{v * 100:.1f} %",
                 ha="center", va="bottom", fontsize=16, weight="bold", color=TEXT)
        ax2.text(cx, v * 0.5, f"n = {n}",
                 ha="center", va="center", fontsize=12, color=BACKGROUND)

    ax2.set_title(f"Жалоба повышает отток в {p1 / p0:.1f} раза",
                  fontsize=17, weight="bold", pad=14, loc="left")
    ax2.set_ylim(0, max(p0, p1) * 1.32)
    ax2.set_ylabel("доля ушедших")
    ax2.yaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f} %")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(GRID)
        ax.spines["bottom"].set_color(GRID)
        ax.grid(axis="y", color=GRID, linewidth=0.8, alpha=0.7)
        ax.set_axisbelow(True)

    fig.text(0.01, 0.015,
             f"features_full.parquet: {n_all} строк после очистки, "
             f"уход {churn_all} ({share_all * 100:.2f} %)",
             fontsize=11, color=MUTED)

    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.28)
    plt.close(fig)

    print(f"строк {n_all}, уход {churn_all}, доля {share_all:.5f}")
    print(f"tenure: уходят {m1:.4f}, не уходят {m0:.4f}, разница {m1 - m0:+.4f}")
    print(f"жалоба: есть n={n1} доля {p1:.4f}; нет n={n0} доля {p0:.4f}; "
          f"отношение {p1 / p0:.2f}")
    print(f"записано: {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())