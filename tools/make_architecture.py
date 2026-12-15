"""Архитектурная диаграмма решения: 7 компонентов и поток событий.

Высота блока и размер шрифта заданы в дюймах и согласованы между собой,
поэтому текст не выходит за рамку. Правая панель выровнена по блокам 5–6,
а точки подключения стрелок разведены — линии не сливаются.

Запуск: python tools/make_architecture.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "docs" / "architecture.png"

PAPER = "#FFFFFF"
TINT = "#E8F3EE"
ACCENT = "#2E7D5B"
INK = "#1F2A26"
MUTED = "#5B6B64"

W, H = 16.0, 9.0
PAD = 0.11
GAP = 0.22
T_SIZE = 11.5
B_SIZE = 9.0
LEAD = 1.4

TITLE = "Архитектура решения: прогнозирование оттока"
SUBTITLE = (
    "7 компонентов · базовые 1–4, дополнительные 5–7 · "
    "FastAPI · PostgreSQL 16 · Kafka 3.8 · Docker Compose"
)
FOOTER = (
    "Поток: XLSX → raw → cleaned → features → mart → обучение → оценка → API → мониторинг.   "
    "События: API → Kafka → consumer → online-хранилище."
)

BLOCKS = [
    ("1", "Источник данных", [
        "E Commerce Dataset.xlsx · 5 630 строк · 18 полей",
        "sha256 загрузки → raw.load_log · повторный запуск не меняет объёмы",
    ]),
    ("2", "Хранилище — PostgreSQL 16", [
        "4 схемы: raw 5 630 · cleaned 5 074 · features 5 074 · mart 5 074",
        "12 таблиц · порт 5433 · метка хранится отдельно от матрицы X",
    ]),
    ("3", "Обработка — ETL", [
        "типы, нормализация 3 пар, дедупликация −556 строк",
        "импутация медианой · 6 индикаторов · one-hot 21 флага стажа",
        "сдвиг customer_id +1470 → 212 пар копий в каноне",
    ]),
    ("4", "ML-обучение", [
        "HistGradientBoostingClassifier · 37 признаков",
        "StratifiedGroupKFold 10 фолдов × 3 повтора · 3 607 групп",
    ]),
    ("5", "ML-оценка", [
        "AP 0.8209 · 95 % ДИ [0.7715; 0.8624] · бутстрэп по группам",
        "канон 2 006 профилей · с утечкой 0.9703 на 5 074 строках",
        "зона 17 %: порог 0.4613 · Precision 0.7918 · Recall 0.7357",
    ]),
    ("6", "API — FastAPI", [
        "9 маршрутов: /predict · /predict/explain · /features/{id} · /events",
        "валидация pydantic extra=forbid · задержка p95 60.56 мс",
    ]),
    ("7", "Мониторинг", [
        "/health · /health/ready · /model/info",
        "24 проверки целостности · 158 тестов · покрытие 60.53 %",
    ]),
]

SIDE = [
    ("Kafka 3.8", [
        "customer.events · 3 партиции",
        "consumer group feature-store-api",
        "смещение после записи",
    ]),
    ("Online-хранилище", [
        "feature_store.online_entity · 5 074",
        "версия на клиента · as-of доступ",
    ]),
]


def block_h(n: int) -> float:
    """Высота блока по числу строк подписей, в дюймах."""
    return 2 * PAD + T_SIZE / 72 + n * B_SIZE * LEAD / 72


def draw_block(ax, x0, x1, top, number, title, lines):
    """Рисует блок основной колонки и возвращает его высоту."""
    h = block_h(len(lines))
    ax.add_patch(
        FancyBboxPatch(
            (x0, top - h),
            x1 - x0,
            h,
            boxstyle="round,pad=0,rounding_size=0.08",
            linewidth=1.6,
            edgecolor=ACCENT,
            facecolor=TINT,
            zorder=2,
        )
    )
    ty = top - PAD - T_SIZE / 72 / 2
    ax.text(x0 + 0.25, ty, number, fontsize=T_SIZE, fontweight="bold",
            color=ACCENT, va="center", ha="left", zorder=3)
    ax.text(x0 + 0.62, ty, title, fontsize=T_SIZE, fontweight="bold",
            color=INK, va="center", ha="left", zorder=3)
    ly = ty - T_SIZE / 72 / 2 - B_SIZE * LEAD / 72 / 2
    for line in lines:
        ax.text(x0 + 0.25, ly, line, fontsize=B_SIZE, color=MUTED,
                va="center", ha="left", zorder=3)
        ly -= B_SIZE * LEAD / 72
    return h


def draw_side(ax, x0, x1, top, title, lines):
    """Рисует боковой блок и возвращает (центр, высота)."""
    h = block_h(len(lines))
    ax.add_patch(
        FancyBboxPatch(
            (x0, top - h),
            x1 - x0,
            h,
            boxstyle="round,pad=0,rounding_size=0.08",
            linewidth=1.4,
            edgecolor=ACCENT,
            facecolor=TINT,
            zorder=3,
        )
    )
    ty = top - PAD - T_SIZE / 72 / 2
    ax.text((x0 + x1) / 2, ty, title, fontsize=T_SIZE, fontweight="bold",
            color=ACCENT, ha="center", va="center", zorder=4)
    ly = ty - T_SIZE / 72 / 2 - B_SIZE * LEAD / 72 / 2
    for line in lines:
        ax.text((x0 + x1) / 2, ly, line, fontsize=B_SIZE, color=MUTED,
                ha="center", va="center", zorder=4)
        ly -= B_SIZE * LEAD / 72
    return top - h / 2, h


def main() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Calibri", "DejaVu Sans", "Arial"]

    fig = plt.figure(figsize=(W, H), dpi=160, facecolor=PAPER)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    ax.text(W / 2, 8.62, TITLE, fontsize=26, fontweight="bold",
            color=INK, ha="center", va="center")
    ax.text(W / 2, 8.22, SUBTITLE, fontsize=11.5, color=MUTED,
            ha="center", va="center")

    # --- основная колонка ------------------------------------------------
    x0, x1 = 0.35, 9.30
    y = 7.86
    tops: list[float] = []
    heights: list[float] = []
    for number, title, lines in BLOCKS:
        h = draw_block(ax, x0, x1, y, number, title, lines)
        tops.append(y)
        heights.append(h)
        y -= h + GAP

    for i in range(len(BLOCKS) - 1):
        ya = tops[i] - heights[i] - 0.03
        yb = tops[i + 1] + 0.03
        ax.add_patch(
            FancyArrowPatch(
                (5.00, ya), (5.00, yb),
                arrowstyle="-|>", mutation_scale=12, linewidth=1.2,
                color=ACCENT, shrinkA=0, shrinkB=0, zorder=1,
            )
        )

    # --- правая панель: Kafka и online-хранилище -------------------------
    px0, px1 = 10.00, 15.65
    kafka_h = block_h(len(SIDE[0][1]))
    online_h = block_h(len(SIDE[1][1]))

    api_c = tops[5] - heights[5] / 2
    ptop = api_c + 0.10 + kafka_h + 0.38 + online_h / 2
    pbot = ptop - (0.10 + kafka_h + 0.10 + online_h + 0.10)

    ax.add_patch(
        FancyBboxPatch(
            (px0, pbot), px1 - px0, ptop - pbot,
            boxstyle="round,pad=0,rounding_size=0.08",
            linewidth=1.2, edgecolor=ACCENT, facecolor=PAPER,
            linestyle=(0, (4, 3)), zorder=2,
        )
    )

    kafka_top = ptop - 0.10
    kafka_c, _ = draw_side(ax, px0 + 0.12, px1 - 0.12, kafka_top,
                           SIDE[0][0], SIDE[0][1])
    online_top = kafka_top - kafka_h - 0.38
    online_c, _ = draw_side(ax, px0 + 0.12, px1 - 0.12, online_top,
                            SIDE[1][0], SIDE[1][1])

    cx = (px0 + px1) / 2

    # Kafka -> online-хранилище: consumer записывает признак
    ax.add_patch(
        FancyArrowPatch(
            (cx, kafka_top - kafka_h), (cx, online_top),
            arrowstyle="-|>", mutation_scale=12, linewidth=1.3,
            color=ACCENT, shrinkA=0, shrinkB=0, zorder=5,
        )
    )

    # API -> Kafka: публикация события; точка входа выше центра блока
    ax.add_patch(
        FancyArrowPatch(
            (x1, api_c + 0.30), (px0, kafka_c),
            arrowstyle="-|>", mutation_scale=13, linewidth=1.5,
            color=ACCENT, shrinkA=0, shrinkB=0, zorder=1,
        )
    )

    # online-хранилище -> API: чтение вектора, строго горизонтально
    ax.add_patch(
        FancyArrowPatch(
            (px0, online_c), (x1, online_c),
            arrowstyle="-|>", mutation_scale=13, linewidth=1.5,
            color=ACCENT, linestyle=(0, (4, 3)),
            shrinkA=0, shrinkB=0, zorder=1,
        )
    )

    ax.text(W / 2, 0.35, FOOTER, fontsize=9.5, color=MUTED,
            ha="center", va="center")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor=PAPER)
    plt.close(fig)
    print(f"записано: {OUT}")


if __name__ == "__main__":
    main()
