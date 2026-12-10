"""Иллюстрации к отчёту о качестве данных и к защите. Версия 2.2.

Запуск:  python docs/make_figures.py
Результат:  docs/figures/fig1..fig7.png

Все числа взяты из фактических прогонов:
  - python -m src.etl_pipeline  (24 проверки, объёмы слоёв)
  - docker compose exec db psql -f sql/queries.sql  (стаж, профиль устройства)
  - аудит блока 1  (метрики моделей, bootstrap, абляция, перестановочный тест)

Ни одно значение не досчитано и не подогнано: если число не измерялось,
его нет на рисунке.

Что исправлено в версии 2.2:
  fig2  — у FancyBboxPatch стоит pad=0. Прежняя версия оставляла встроенный
          отступ 0.3 единицы данных, из-за чего карточки расширялись
          с 0.80 до 1.40 и наезжали друг на друга. Теперь ширина 0.76,
          шаг 1.0, зазор 0.24, стрелки помещаются.

Что было исправлено в версии 2.1 (относительно 1.0):
  fig1  — подписи процентов не перечёркнуты; «обрыв» вынесен в свободное поле,
          стрелка стоит в разрыве между столбцами 1 и 2;
  fig4  — легенда выведена под ось и не перекрывает столбец HGB;
  fig5  — AP и recall собраны в одну двухстрочную подпись над столбцом;
  fig7  — опорные линии описаны в легенде, прирост показан меркой справа.
"""

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from pathlib import Path

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.unicode_minus': False,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.edgecolor': '#999999',
    'axes.labelcolor': '#222222',
    'text.color': '#222222',
    'xtick.color': '#333333',
    'ytick.color': '#333333',
    'axes.titlesize': 13,
    'axes.labelsize': 11,
})

OUT = Path(__file__).resolve().parent / 'figures'
OUT.mkdir(exist_ok=True)

RED = '#c0392b'
BLUE = '#5b8db8'
ORANGE = '#d68910'
GREEN = '#2f7d55'
GREY = '#b0b0b0'


def save(fig, name):
    path = OUT / name
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('  ', path.name)


# ---------------------------------------------------------------- рисунок 1
def fig1_tenure():
    """Отток по стажу: плато 0-1, обрыв на 2, полное отсутствие оттока с 22."""
    n = {0: 457, 1: 619, 2: 152, 3: 176, 4: 185, 5: 189, 6: 166, 7: 195,
         8: 233, 9: 228, 10: 196, 11: 174, 12: 158, 13: 163, 14: 158, 15: 143,
         16: 137, 17: 97, 18: 110, 19: 125, 20: 99, 21: 74}
    k = {0: 243, 1: 309, 2: 12, 3: 15, 4: 16, 5: 15, 6: 6, 7: 13,
         8: 13, 9: 12, 10: 14, 11: 9, 12: 6, 13: 13, 14: 14, 15: 10,
         16: 10, 17: 4, 18: 6, 19: 9, 20: 14, 21: 10}

    # индексы: 0 = нет данных, 1..22 = стаж 0..21, 23 = группа 22-61
    labels = ['нет\nданных'] + [str(t) for t in range(22)] + ['22–61']
    rates = [68 / 231] + [k[t] / n[t] for t in range(22)] + [0.0]

    colors = [GREY]
    for t in range(22):
        colors.append(RED if t <= 1 else (ORANGE if t >= 20 else BLUE))
    colors.append(GREEN)

    fig, ax = plt.subplots(figsize=(13.4, 6.6), dpi=190)
    x = np.arange(len(labels))
    bars = ax.bar(x, [r * 100 for r in rates], color=colors, width=0.76,
                  edgecolor='white', linewidth=0.9, zorder=3)
    bars[-1].set_hatch('///')
    bars[-1].set_edgecolor('#1e5c3e')

    ax.axhline(16.57, color='#333333', linestyle='--', linewidth=1.2, zorder=4)
    ax.text(9.0, 18.3, 'средняя доля оттока 16.57%', ha='left',
            fontsize=9.5, color='#333333')

    for i in (0, 1, 2, 3, 21, 22, 23):
        ax.text(i, rates[i] * 100 + 1.6, f'{rates[i] * 100:.0f}%',
                ha='center', fontsize=9.5, weight='bold', color='#222222')

    # обрыв: вертикальная мерка ровно в разрыве между стажем 1 и 2
    ax.annotate('', xy=(2.5, rates[2] * 100), xytext=(2.5, rates[3] * 100),
                arrowprops=dict(arrowstyle='<|-|>', color='#7a1f1f', lw=1.8))
    ax.text(3.45, 43.0, 'обрыв −42 п.п.\nмежду стажем 1 и 2',
            ha='left', va='center', fontsize=10, color='#7a1f1f')

    # нулевой блок: подпись справа от последнего столбца, стрелка вниз
    ax.annotate('', xy=(23.0, 1.8), xytext=(23.0, 21.0),
                arrowprops=dict(arrowstyle='->', color='#2f7d55', lw=1.6))
    ax.text(23.0, 23.0,
            '609 клиентов:\n605 со стажем 22–31\nи 4 со значениями 50, 51, 60, 61\nушло 0',
            ha='center', va='bottom', fontsize=9.5, color='#1e5c3e')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Доля оттока, %')
    ax.set_xlabel('Стаж клиента, месяцев (`Tenure`)')
    ax.set_ylim(0, 62)
    ax.set_xlim(-0.8, 24.8)
    ax.set_title('Отток по стажу: плато, обрыв и полное отсутствие оттока при 22+\n'
                 'cleaned, 5074 клиента, 841 ушёл', weight='bold', pad=14)
    ax.grid(axis='y', color='#e8e8e8', zorder=0)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)

    handles = [Rectangle((0, 0), 1, 1, color=RED),
               Rectangle((0, 0), 1, 1, color=BLUE),
               Rectangle((0, 0), 1, 1, color=ORANGE),
               Rectangle((0, 0), 1, 1, color=GREEN, hatch='///'),
               Rectangle((0, 0), 1, 1, color=GREY)]
    ax.legend(handles,
              ['стаж 0–1: 51.3%', 'стаж 2–19: 6.6%', 'стаж 20–21: 13.8%',
               'стаж 22–61: 0.0%', 'стаж не указан: 29.4%'],
              fontsize=9.5, loc='upper center', ncol=5, frameon=False,
              bbox_to_anchor=(0.5, -0.15))

    save(fig, 'fig1_tenure.png')


# ---------------------------------------------------------------- рисунок 2
def fig2_layers():
    """Путь строки через слои: цепочка из пяти карточек.

    Важно: у boxstyle 'round' есть встроенный отступ pad=0.3 в единицах
    данных. Без явного pad=0 карточка шириной 0.76 расширяется до 1.36
    и наезжает на соседнюю. Поэтому pad задан нулём.
    """
    cards = [
        ('5630', 'raw', '#7f9cb8',
         'источник как есть,\nвсе колонки text', False),
        ('− 556', 'строк', RED,
         'копии по 18 признакам,\nтолько CustomerID\nразличается', True),
        ('5074', 'cleaned', '#5b8db8',
         'типы, 3 пары\nнормализации,\nчестные NULL', False),
        ('5074', 'features', '#d68910',
         'импутация медианой,\n6 индикаторов,\none-hot, 2 флага', False),
        ('5074', 'mart', '#8e6a9e',
         'метка отдельно от X,\nодна версия\nна клиента', False),
    ]

    fig, ax = plt.subplots(figsize=(13.2, 4.2), dpi=190)
    ax.set_xlim(-0.62, 4.62)
    ax.set_ylim(-1.48, 0.86)
    ax.axis('off')

    for i, (count, name, color, desc, light) in enumerate(cards):
        ax.add_patch(FancyBboxPatch(
            (i - 0.38, -0.31), 0.76, 0.62,
            boxstyle='round,pad=0,rounding_size=0.07',
            linewidth=1.8, edgecolor=color,
            facecolor=color,
            alpha=0.15 if light else 0.95, zorder=2))

        if light:
            ax.text(i, 0.10, count, ha='center', va='center',
                    fontsize=15, weight='bold', color=color, zorder=3)
            ax.text(i, -0.17, name, ha='center', va='center',
                    fontsize=9.5, color=color, zorder=3)
        else:
            ax.text(i, 0.10, count, ha='center', va='center',
                    fontsize=17, weight='bold', color='white', zorder=3)
            ax.text(i, -0.17, name, ha='center', va='center',
                    fontsize=11, weight='bold', color='white', zorder=3)

        ax.text(i, -0.44, desc, ha='center', va='top',
                fontsize=8.4, color='#333333', linespacing=1.4)

    for i in range(len(cards) - 1):
        ax.annotate('', xy=(i + 0.58, 0.0), xytext=(i + 0.40, 0.0),
                    arrowprops=dict(arrowstyle='-|>', color='#8a8a8a', lw=2.2))

    ax.text(2.0, 0.54, '5630 = 5074 + 556', ha='center', va='center',
            fontsize=12.5, weight='bold', color='#2f7d55')
    ax.text(2.0, -1.04,
            'единственное сокращение объёма — 556 дубликатов, '
            'далее строки сохраняются на всех слоях\n'
            'проверки C03, C07, C14',
            ha='center', va='top', fontsize=9.5, color='#555555',
            linespacing=1.4)

    ax.set_title('Путь данных через четыре слоя', fontsize=13,
                 weight='bold', pad=12)
    save(fig, 'fig2_layers.png')


# ---------------------------------------------------------------- рисунок 3
def fig3_phone():
    """Уровень Phone: профиль в двух половинах файла."""
    halves = ['строки 1–2815', 'строки 2816–5630']
    levels = ['Mobile Phone', 'Computer', 'Phone']
    n = [[1051, 817, 947], [1714, 817, 284]]
    rate = [[0.122, 0.198, 0.194], [0.128, 0.198, 0.324]]
    colors = [BLUE, ORANGE, RED]

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), dpi=190)

    x = np.arange(2)
    w = 0.26
    for i, lv in enumerate(levels):
        vals = [rate[0][i] * 100, rate[1][i] * 100]
        axes[0].bar(x + (i - 1) * w, vals, w, label=lv,
                    color=colors[i], edgecolor='white', linewidth=1.2)
        for j, v in enumerate(vals):
            axes[0].text(x[j] + (i - 1) * w, v + 0.7, f'{v:.1f}%',
                         ha='center', fontsize=9, weight='bold')

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(halves, fontsize=10)
    axes[0].set_ylabel('Доля оттока, %')
    axes[0].set_ylim(0, 40)
    axes[0].set_title('Отток по уровню устройства', fontsize=11.5, weight='bold')
    axes[0].legend(fontsize=9.5, frameon=False, loc='upper left')
    axes[0].grid(axis='y', color='#e8e8e8')
    axes[0].set_axisbelow(True)
    for s in ('top', 'right'):
        axes[0].spines[s].set_visible(False)

    for i, lv in enumerate(levels):
        vals = [n[0][i], n[1][i]]
        axes[1].bar(x + (i - 1) * w, vals, w, label=lv,
                    color=colors[i], edgecolor='white', linewidth=1.2)
        for j, v in enumerate(vals):
            axes[1].text(x[j] + (i - 1) * w, v + 30, f'{v}', ha='center',
                         fontsize=9, weight='bold')

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(halves, fontsize=10)
    axes[1].set_ylabel('Клиентов')
    axes[1].set_ylim(0, 1950)
    axes[1].set_title('Состав половин файла', fontsize=11.5, weight='bold')
    axes[1].grid(axis='y', color='#e8e8e8')
    axes[1].set_axisbelow(True)
    for s in ('top', 'right'):
        axes[1].spines[s].set_visible(False)

    fig.suptitle('Уровень `Phone` — не копия `Mobile Phone`: '
                 'профиль воспроизводится в обеих половинах файла',
                 fontsize=12.5, weight='bold', y=1.02)
    save(fig, 'fig3_phone.png')


# ---------------------------------------------------------------- рисунок 4
def fig4_models():
    """Три конфигурации: AP, ROC, recall при precision >= 0.70."""
    models = ['LogReg\nraw', 'LogReg\n+ флаги', 'HGB\ntuned']
    ap = [0.7049, 0.7304, 0.9094]
    roc = [0.8880, 0.9020, 0.9782]
    rec = [0.570, 0.603, 0.932]

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.6), dpi=190,
                             gridspec_kw={'width_ratios': [1.55, 1]})

    x = np.arange(3)
    w = 0.36
    b1 = axes[0].bar(x - w / 2, ap, w, label='AP', color='#3f6fa8')
    b2 = axes[0].bar(x + w / 2, roc, w, label='ROC-AUC', color='#9fc0dd')
    for bars in (b1, b2):
        for b in bars:
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.013,
                         f'{b.get_height():.4f}', ha='center', fontsize=9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, fontsize=10)
    axes[0].set_ylim(0, 1.09)
    axes[0].set_ylabel('Значение метрики')
    axes[0].set_title('Площади: AP и ROC-AUC', fontsize=11.5, weight='bold')
    axes[0].legend(fontsize=10, frameon=False, loc='upper center',
                   ncol=2, bbox_to_anchor=(0.5, -0.22))
    axes[0].grid(axis='y', color='#e8e8e8')
    axes[0].set_axisbelow(True)
    for s in ('top', 'right'):
        axes[0].spines[s].set_visible(False)

    bars = axes[1].bar(x, rec, 0.5, color=['#9fb8cf', '#7fa8c9', GREEN])
    axes[1].axhline(0.65, color='#c0392b', linestyle='--', linewidth=1.4)
    axes[1].text(-0.42, 0.675, 'норматив 0.65', ha='left', fontsize=9,
                 color='#c0392b')
    for b in bars:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.025,
                     f'{b.get_height():.3f}', ha='center', fontsize=10,
                     weight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, fontsize=10)
    axes[1].set_ylim(0, 1.12)
    axes[1].set_ylabel('Recall при precision ≥ 0.70')
    axes[1].set_title('Рабочая точка', fontsize=11.5, weight='bold')
    axes[1].grid(axis='y', color='#e8e8e8')
    axes[1].set_axisbelow(True)
    for s in ('top', 'right'):
        axes[1].spines[s].set_visible(False)

    fig.suptitle('Превосходство бустинга: +0.2036 AP при MDE 0.0424\n'
                 '5-fold × 3 повтора, 5074 строки',
                 fontsize=12, weight='bold', y=1.04)
    save(fig, 'fig4_models.png')


# ---------------------------------------------------------------- рисунок 5
def fig5_robustness():
    """Три способа оценки сходятся; в отчёт идёт консервативная граница."""
    names = ['все строки\n(с дубликатами)', 'дедуплицированные\n(канон)',
             'GroupKFold\nпо 18 признакам']
    ap = [0.9273, 0.9094, 0.8822]
    rec = [0.949, 0.932, 0.892]

    fig, ax = plt.subplots(figsize=(10.6, 5.2), dpi=190)
    x = np.arange(3)
    bars = ax.bar(x, ap, 0.46, color=['#b8c9d9', '#5b8db8', '#2f7d55'],
                  edgecolor='white', linewidth=1.2, zorder=3)
    for b, v, r in zip(bars, ap, rec):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.009,
                f'{v:.4f}\nR = {r:.3f}', ha='center', va='bottom',
                fontsize=10.5, weight='bold', color='#222222')

    ax.axhspan(0.9273 - 0.0424, 0.9273 + 0.0424, color='#f2e9d8', zorder=0)
    ax.text(-0.45, 0.9325, 'полоса шириной MDE = 0.0424',
            fontsize=9, color='#8a6d3b', ha='left')

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0.78, 0.99)
    ax.set_ylabel('AP')
    ax.set_title('Устойчивость оценки: разброс 0.0451 при ширине MDE 0.0424\n'
                 'в отчёт идёт консервативная граница AP 0.8822, R 0.892',
                 weight='bold', pad=12)
    ax.grid(axis='y', color='#e8e8e8', zorder=1)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)

    save(fig, 'fig5_robustness.png')


# ---------------------------------------------------------------- рисунок 6
def fig6_ordinal():
    """Монотонность порядковых шкал."""
    sat = [11.5, 12.6, 17.2, 17.1, 23.8]
    dev = [9.4, 9.4, 14.9, 16.5, 22.5, 34.6]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=190)

    panels = [
        (sat, 'SatisfactionScore', 'Оценка удовлетворённости, баллы'),
        (dev, 'NumberOfDeviceRegistered', 'Число зарегистрированных устройств'),
    ]
    for ax, (vals, title, xlabel) in zip(axes, panels):
        xs = np.arange(1, len(vals) + 1)
        ax.plot(xs, vals, marker='o', markersize=8, linewidth=2.4,
                color='#3f6fa8', markerfacecolor='white', markeredgewidth=2)
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 1.4, f'{v:.1f}%', ha='center', fontsize=9.5)
        ax.set_xticks(xs)
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Доля оттока, %')
        ax.set_ylim(0, max(vals) * 1.38)
        ax.set_title('`' + title + '`', fontsize=11, weight='bold')
        ax.grid(color='#ececec')
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)

    fig.suptitle('Обе порядковые шкалы растут монотонно — '
                 'линейная трактовка допустима',
                 fontsize=12, weight='bold', y=1.03)
    save(fig, 'fig6_ordinal.png')


# ---------------------------------------------------------------- рисунок 7
def fig7_checks():
    """Четыре независимые проверки отсутствия самообмана."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4), dpi=190)

    labels = ['реальная\nметка', 'перемешанная\nметка']
    ap = [0.9094, 0.1681]
    roc = [0.9782, 0.4966]
    x = np.arange(2)
    w = 0.34
    b1 = axes[0].bar(x - w / 2, ap, w, label='AP', color='#3f6fa8')
    b2 = axes[0].bar(x + w / 2, roc, w, label='ROC-AUC', color='#9fc0dd')
    for bars in (b1, b2):
        for b in bars:
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.016,
                         f'{b.get_height():.3f}', ha='center', fontsize=9.5)
    axes[0].axhline(0.1657, color='#c0392b', linestyle=':', linewidth=1.6,
                    label='доля оттока 0.1657')
    axes[0].axhline(0.5, color='#888888', linestyle=':', linewidth=1.6,
                    label='случайный уровень 0.50')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=10)
    axes[0].set_xlim(-0.6, 1.6)
    axes[0].set_ylim(0, 1.30)
    axes[0].set_ylabel('Значение')
    axes[0].set_title('Перестановочный тест: утечки нет', fontsize=11.5,
                      weight='bold')
    axes[0].legend(fontsize=8.8, frameon=False, loc='upper center',
                   ncol=2, bbox_to_anchor=(0.5, 0.99))
    axes[0].grid(axis='y', color='#e8e8e8')
    axes[0].set_axisbelow(True)
    for s in ('top', 'right'):
        axes[0].spines[s].set_visible(False)

    names = ['правило\nиз 3 условий', 'абляция:\n3 признака', 'полный\nнабор']
    vals = [0.4030, 0.6626, 0.9094]
    cols = ['#c9c9c9', '#9fc0dd', '#3f6fa8']
    bars = axes[1].bar(np.arange(3), vals, 0.48, color=cols,
                       edgecolor='white', linewidth=1.2)
    for b, v in zip(bars, vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.02, f'{v:.4f}',
                     ha='center', fontsize=10, weight='bold')

    # мерка прироста: от уровня правила до финальной модели, справа от оси
    axes[1].annotate('', xy=(2.42, 0.9094), xytext=(2.42, 0.4030),
                     arrowprops=dict(arrowstyle='<|-|>', color='#7a1f1f', lw=1.5))
    axes[1].text(2.56, 0.656, 'прирост\n+0.5064\nнад правилом', ha='left',
                 va='center', fontsize=9, color='#7a1f1f')

    axes[1].set_xticks(np.arange(3))
    axes[1].set_xticklabels(names, fontsize=10)
    axes[1].set_xlim(-0.62, 3.25)
    axes[1].set_ylim(0, 1.04)
    axes[1].set_ylabel('AP')
    axes[1].set_title('Модель против правила и против абляции',
                      fontsize=11.5, weight='bold')
    axes[1].grid(axis='y', color='#e8e8e8')
    axes[1].set_axisbelow(True)
    for s in ('top', 'right'):
        axes[1].spines[s].set_visible(False)

    fig.suptitle('Четыре независимые проверки: утечки нет, '
                 'связь не сводится к правилу',
                 fontsize=12, weight='bold', y=1.04)
    save(fig, 'fig7_checks.png')


if __name__ == '__main__':
    print('рисунки:')
    fig1_tenure()
    fig2_layers()
    fig3_phone()
    fig4_models()
    fig5_robustness()
    fig6_ordinal()
    fig7_checks()
    print('готово, папка:', OUT)
