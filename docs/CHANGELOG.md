# История изменений

## 0.2 — 2026-12-15

### Добавлено
- `docs/environment.md` — версии окружения (Д-10)
- `requirements_lock.txt` — 149 пакетов (Д-10)
- `.env.example` — переменные PostgreSQL, Redis, Kafka (Д-10)

### Исправлено
- Упоминание видео в докстроке `/customers` (Д-19)

### Изменено
- Внутренние документы убраны из индекса git (Д-17)

## 0.1 — 2026-12-14

### Добавлено
- `data/processed/contribs.parquet` — 36 108 вкладов (2006 × 18)
- `tools/` — 29 скриптов проверок
- `docs/*.csv` — 21 выгрузка результатов
- `docs/logs/plateau_2026-12-14.txt`
- `docs/numbers.md` — сводка чисел
- `src/procedure.py`

### Изменено
- `app/main.py` — вклады без двойного округления, `honest_ap()`, `/health` с `вклады`
- `app/static/index.html` — словарь из имён таблицы, все 18 групп