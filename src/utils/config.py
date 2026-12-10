"""Константы проекта: пути, имена, ожидаемые числа."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / 'data' / 'raw'
SQL_DIR = ROOT / 'sql'
DOCS_DIR = ROOT / 'docs'

DATA_FILE = 'E Commerce Dataset.xlsx'
SHEET = 'E Comm'

FILE_SHA256 = ('db70f1e34bc5326887ea3fb3d2a0854e82c577d55ef3a76fdfb25328631bd44d')

ANCHOR_DATE = '2026-01-01'

EXPECTED_RAW = 5630
EXPECTED_CLEANED = 5074
EXPECTED_POSITIVES = 841
EXPECTED_CHURN_RATE = '0.1657'

# Словарь признаков: 18 строк, из них 11 обслуживает онлайн-хранилище.
# Это НЕ число признаков модели — их 37, они получаются из этих 18
# при сборке витрины features.customer_features.
N_SOURCE_FEATURES = 18
N_STORE_FEATURES = 11

# Версия модели. Меняется вручную при изменении набора признаков или
# параметров HGB. Не хеш артефакта: модель обучается при старте API,
# файла .pkl пока нет — его добавит 04_final_model.ipynb.
MODEL_VERSION = "hgb-37-isotonic-v1"
