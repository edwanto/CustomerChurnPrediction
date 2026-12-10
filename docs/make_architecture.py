"""Схема слоёв данных. Запуск: python docs/make_architecture.py"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

OUT = Path(__file__).resolve().parent / 'architecture.png'

fig, ax = plt.subplots(figsize=(14, 9), dpi=200)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')

ax.text(50, 96, 'Слои данных проекта прогнозирования оттока',
        ha='center', va='center', fontsize=17, weight='bold')
ax.text(50, 91.5,
        'PostgreSQL 16 · docker compose · порт 5433 · 4 схемы · 12 таблиц',
        ha='center', va='center', fontsize=10, color='#555555')

LAYERS = [
    ('raw', '#eaf1fa', '#3f6fa8', 70,
     ['churn_source — исходные строки как текст',
      'load_log — sha256 и время загрузки'],
     '5 630'),
    ('cleaned', '#e8f5ee', '#2f7d55', 52,
     ['customers · rows_rejected · rows_flagged',
      'category_map · quality_checks · v_norm · v_dedup'],
     '5 074'),
    ('features', '#fdf1e3', '#b0762a', 34,
     ['customer_features — 39 колонок, метки нет',
      'feature_dictionary — 18 признаков, 11 кандидатов'],
     '5 074'),
    ('mart', '#f3e9f7', '#7a4a92', 16,
     ['churn_labels — 841 позитив',
      'customer_snapshot — одна версия на клиента'],
     '5 074'),
]

X, W, H = 4, 62, 13

for name, face, edge, y, body, rows in LAYERS:
    ax.add_patch(FancyBboxPatch((X, y), W, H,
                                boxstyle='round,rounding_size=1.2',
                                linewidth=1.8, edgecolor=edge, facecolor=face))
    ax.text(X + 2.5, y + H - 4, name, fontsize=14, weight='bold',
            color=edge, va='center')
    for i, line in enumerate(body):
        ax.text(X + 2.5, y + H - 8 - i * 3.2, line,
                fontsize=9.5, color='#333333', va='center')
    ax.text(X + W - 3, y + H - 4, rows, fontsize=13, weight='bold',
            color=edge, ha='right', va='center')

FLOW = ['типы, нормализация 3 пар,\nдедупликация −556 строк',
        'импутация медианой, 6 индикаторов,\none-hot, 2 флага',
        'метка отдельно от матрицы X,\nas-of доступ']

for i, label in enumerate(FLOW):
    y_top = 70 - i * 18
    y_bot = y_top - 5
    ax.annotate('', xy=(35, y_bot), xytext=(35, y_top),
                arrowprops=dict(arrowstyle='-|>', lw=2.2, color='#888888'))
    ax.text(38, (y_top + y_bot) / 2, label, fontsize=9,
            color='#444444', va='center')

# панель проверок
ax.add_patch(FancyBboxPatch((4, 2), 92, 10,
                            boxstyle='round,rounding_size=1.2',
                            linewidth=1.4, edgecolor='#2f7d55',
                            facecolor='#f0f7f2'))
ax.text(8, 8.6, 'Контроль целостности: 24 проверки из 24',
        fontsize=12, weight='bold', color='#2f7d55', va='center')
ax.text(8, 4.8,
        'пайплайн → cleaned.quality_checks · sql/queries.sql автономно через psql · '
        'повторный запуск не меняет объёмы',
        fontsize=9.5, color='#333333', va='center')

# подпись справа от слоёв
ax.text(69, 78, 'Слой источников:\nничего не меняется,\nвсегда можно перезалить',
        fontsize=9.5, color='#3f6fa8', va='top')
ax.text(69, 60, 'Честные NULL,\nсомнительные строки\nпомечены, не удалены',
        fontsize=9.5, color='#2f7d55', va='top')
ax.text(69, 42, 'Целевой переменной\nнет физически:\nутечка исключена',
        fontsize=9.5, color='#b0762a', va='top')
ax.text(69, 24, 'Метка отдельно,\nистория по клиенту,\nas-of доступ',
        fontsize=9.5, color='#7a4a92', va='top')

fig.savefig(OUT, bbox_inches='tight', facecolor='white')
print('сохранено:', OUT)
