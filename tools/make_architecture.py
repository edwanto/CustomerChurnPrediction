"""Архитектурная диаграмма решения: 7 компонентов по п. 1.2 задания.

Базовые: источник данных, хранилище, обработка, ML-обучение.
Дополнительные: ML-оценка, API, мониторинг.
Плюс потоковые компоненты: Kafka и online-хранилище.

Запуск: python tools/make_architecture.py
Результат: docs/architecture.png, 2560x1440 (16:9)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "docs" / "architecture.png"

plt.rcParams["font.family"] = "DejaVu Sans"

INK = "#111827"
DIM = "#6b7280"
MAIN = "#1f4e79"
SIDE = "#7c5cbf"

W, H = 160, 90
X, BW, BH, GAP = 6, 92, 8.6, 2.4
TOP = 80


def block(ax, x, y, w, h, num, title, lines, color, fill):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0,rounding_size=1.2",
        linewidth=2, edgecolor=color, facecolor=fill, zorder=2))
    ax.text(x + 2.5, y + h - 2.7, f"{num}", fontsize=11.5, fontweight="bold",
            color=color, va="center", ha="left", zorder=3)
    ax.text(x + 7.5, y + h - 2.7, title, fontsize=13, fontweight="bold",
            color=color, va="center", ha="left", zorder=3)
    for i, line in enumerate(lines):
        ax.text(x + 2.5, y + h - 6.3 - i * 2.7, line, fontsize=9.5,
                color=INK, va="center", ha="left", zorder=3)


def arrow(ax, x1, y1, x2, y2, color=MAIN, dashed=False):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=15,
        linewidth=1.8, color=color, zorder=1,
        linestyle=(0, (5, 3)) if dashed else "solid",
        shrinkA=0, shrinkB=0))


def main() -> None:
    fig, ax = plt.subplots(figsize=(16, 9), dpi=160)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(W / 2, 86.5, "Архитектура решения: прогнозирование оттока",
            fontsize=22, fontweight="bold", color=INK, ha="center", va="center")
    ax.text(W / 2, 82.8,
            "7 компонентов · базовые 1–4, дополнительные 5–7 · "
            "FastAPI · PostgreSQL 16 · Kafka 3.8 · Docker Compose",
            fontsize=11, color=DIM, ha="center", va="center")

    blocks = [
        ("Источник данных",
         ["E Commerce Dataset.xlsx · 5 630 строк · 18 полей",
          "sha256 загрузки → raw.load_log · повторный запуск не меняет объёмы"]),
        ("Хранилище — PostgreSQL 16",
         ["4 схемы: raw 5 630 · cleaned 5 074 · features 5 074 · mart 5 074",
          "12 таблиц · порт 5433 · метка хранится отдельно от матрицы X"]),
        ("Обработка — ETL",
         ["типы, нормализация 3 пар, дедупликация −556 строк",
          "импутация медианой · 6 индикаторов · one-hot · 2 флага стажа",
          "сдвиг customer_id +1470 → 212 пар копий в каноне"]),
        ("ML-обучение",
         ["HistGradientBoostingClassifier · 37 признаков",
          "StratifiedGroupKFold 10 фолдов × 3 повтора · 3 607 групп",
          "4 алгоритма · 5 оценщиков изотонной калибровки"]),
        ("ML-оценка",
         ["AP 0.8209 · 95 % ДИ [0.7715; 0.8624] · бутстрэп по группам",
          "канон 2 006 профилей · с утечкой 0.9703 на 5 074 строках",
          "зона 17 %: порог 0.4613 · Precision 0.7918 · Recall 0.7357"]),
        ("API — FastAPI",
         ["9 маршрутов: /predict · /predict/explain · /features/{id} · /events",
          "валидация pydantic extra=forbid · задержка p95 60.56 мс"]),
        ("Мониторинг",
         ["/health · /health/ready · /model/info",
          "24 проверки целостности · 158 тестов · покрытие 60.53 %"]),
    ]

    ys = []
    for i, (title, lines) in enumerate(blocks):
        y = TOP - i * (BH + GAP) - BH
        ys.append(y)
        block(ax, X, y, BW, BH, i + 1, title, lines, MAIN, "#eef4fa")

    cx = X + BW / 2
    for i in range(len(blocks) - 1):
        arrow(ax, cx, ys[i], cx, ys[i + 1] + BH)

    sx, sw = 106, 48
    kafka_y = ys[2]
    online_y = ys[3]

    block(ax, sx, kafka_y, sw, BH, "K", "Kafka 3.8",
          ["customer.events · 3 партиции",
           "consumer group feature-store-api",
           "смещение после записи"], SIDE, "#f3effb")
    block(ax, sx, online_y, sw, BH, "O", "Online-хранилище",
          ["feature_store.online_entity · 5 074",
           "версия на клиента · as-of доступ"], SIDE, "#f3effb")

    arrow(ax, X + BW, kafka_y + BH / 2, sx, kafka_y + BH / 2, SIDE)
    arrow(ax, sx + sw / 2, kafka_y, sx + sw / 2, online_y + BH, SIDE)
    arrow(ax, sx, online_y + BH / 2, X + BW, online_y + BH / 2, SIDE, dashed=True)

    ax.text(W / 2, 2.2,
            "Поток: XLSX → raw → cleaned → features → mart → обучение → "
            "оценка → API → мониторинг.  События: API → Kafka → consumer → "
            "online-хранилище.",
            fontsize=9, color=DIM, ha="center", va="center")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"записано: {OUT}")


if __name__ == "__main__":
    main()
