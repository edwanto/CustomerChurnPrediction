# -*- coding: utf-8 -*-
"""Предполётная проверка ETL: только чтение, ничего не меняется.

    python tools/preflight_etl.py

Зачем. Конвейер src.etl_pipeline делает TRUNCATE и заливает заново. До запуска
надо знать три вещи:

  1. тот ли исходный Excel (sha256 против FILE_SHA256 в config.py);
  2. что сейчас лежит в базе — есть ли данные и совпадают ли числа
     с EXPECTED_RAW / EXPECTED_CLEANED / EXPECTED_POSITIVES;
  3. терялись ли метки при дедупликации. Ключ в clean.py — 18 полей БЕЗ churn,
     поэтому строки с одинаковыми признаками и РАЗНЫМИ метками схлопываются,
     и метка отклонённой строки теряется молча. Таблица cleaned.rows_rejected
     хранит source_row_num и kept_row_num — сравнение даёт точный ответ.

Плюс два побочных вопроса: пропуски day_since_last_order (импутируется
медианой, но флаг для него в конвейере не создаётся) и кто читает
mart.customer_churn_scores — её TRUNCATE опустошает, а ETL не заполняет.

Все запросы — SELECT. Хеш читается с диска.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils.config import (  # noqa: E402
    DATA_FILE, EXPECTED_CLEANED, EXPECTED_CHURN_RATE, EXPECTED_POSITIVES,
    EXPECTED_RAW, FILE_SHA256, SHEET, SRC_DIR,
)
from src.utils.db import get_engine  # noqa: E402

TABLES = [
    "raw.load_log", "raw.churn_source",
    "cleaned.customers", "cleaned.rows_rejected", "cleaned.rows_flagged",
    "cleaned.category_map", "cleaned.quality_checks",
    "features.customer_features", "features.feature_dictionary",
    "mart.churn_labels", "mart.customer_snapshot", "mart.customer_churn_scores",
]

KEY_COLS = [
    "tenure", "preferred_login_device", "city_tier", "warehouse_to_home",
    "preferred_payment_mode", "gender", "hour_spend_on_app",
    "number_of_device_registered", "prefered_order_cat", "satisfaction_score",
    "marital_status", "number_of_address", "complain",
    "order_amount_hike_fromlast_year", "coupon_used", "order_count",
    "day_since_last_order", "cashback_amount",
]


# --------------------------------------------------------------- утилиты
def q(eng, sql: str, params: dict | None = None) -> pd.DataFrame:
    with eng.connect() as conn:
        return pd.read_sql(text(sql), conn, params=params or {})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def exists(eng, name: str) -> bool:
    try:
        df = q(eng, "select to_regclass(:n) as t", {"n": name})
        return df["t"].iloc[0] is not None
    except Exception:  # noqa: BLE001
        return False


def count(eng, table: str) -> int | None:
    try:
        return int(q(eng, f"select count(*) as c from {table}")["c"].iloc[0])
    except Exception as exc:  # noqa: BLE001
        print(f"    {table:<30} ошибка: {str(exc)[:60]}")
        return None


def head_line(title: str) -> None:
    print("\n" + title)
    print("-" * len(title))


# ------------------------------------------------------------------ шаги
def check_file() -> bool:
    head_line("1. исходный файл")
    p = SRC_DIR / DATA_FILE
    print(f"путь:  {p}")
    if not p.exists():
        print("  ФАЙЛА НЕТ — конвейер остановится на первом шаге")
        return False
    got = sha256_file(p)
    print(f"sha256: {got}")
    print(f"в config: {FILE_SHA256}")
    same = got == FILE_SHA256
    print(f"  {'СОВПАДАЕТ — тот самый файл' if same else 'НЕ СОВПАДАЕТ — другой файл!'}")
    print(f"размер: {p.stat().st_size / 1024:.1f} КБ, лист ожидается '{SHEET}'")
    return same


def check_tables(eng) -> dict:
    head_line("2. что сейчас в базе")
    out = {}
    for t in TABLES:
        if not exists(eng, t):
            print(f"    {t:<30} НЕТ ТАБЛИЦЫ")
            out[t] = None
            continue
        n = count(eng, t)
        out[t] = n
        print(f"    {t:<30} {n if n is not None else '-'}")

    if out.get("raw.churn_source") is None:
        print("\n  база пуста или не поднята — пересборка наполнит всё с нуля")
        return out

    print()
    checks = [
        ("raw.churn_source", EXPECTED_RAW, "EXPECTED_RAW"),
        ("cleaned.customers", EXPECTED_CLEANED, "EXPECTED_CLEANED"),
    ]
    for table, expected, label in checks:
        n = out.get(table)
        if n is None:
            continue
        mark = "OK" if n == expected else f"НЕ СХОДИТСЯ, ждём {expected}"
        print(f"  {label}: {n}  {mark}")

    pos = count(eng, "cleaned.customers where churn = 1")
    if pos is not None:
        mark = "OK" if pos == EXPECTED_POSITIVES else f"НЕ СХОДИТСЯ, ждём {EXPECTED_POSITIVES}"
        print(f"  позитивов: {pos}  {mark}")
        n = out.get("cleaned.customers") or 0
        if n:
            print(f"  доля ухода: {pos / n:.4f} (в config {EXPECTED_CHURN_RATE})")
    return out


def check_lost_labels(eng) -> None:
    head_line("3. ГЛАВНОЕ: терялись ли метки при дедупликации")
    print("ключ дедупликации в clean.py — 18 полей БЕЗ churn;")
    print("строки с одинаковыми признаками и разными метками схлопываются молча.")
    print()

    if not exists(eng, "cleaned.rows_rejected"):
        print("  cleaned.rows_rejected отсутствует — проверить нечего")
        return

    n_rej = count(eng, "cleaned.rows_rejected")
    print(f"отклонённых строк: {n_rej}")

    try:
        df = q(eng, """
            select
                count(*) as n_pairs,
                count(*) filter (where cast(r.churn as smallint)
                                       is distinct from
                                       cast(k.churn as smallint)) as n_diff,
                count(*) filter (where r.churn is null) as n_null_rej,
                count(*) filter (where k.churn is null) as n_null_kept
            from cleaned.rows_rejected rej
            join raw.churn_source r
              on r.load_id = rej.load_id
             and r.row_num = rej.source_row_num
            join raw.churn_source k
              on k.load_id = rej.load_id
             and k.row_num = rej.kept_row_num
        """)
        row = df.iloc[0]
        n_pairs = int(row["n_pairs"])
        n_diff = int(row["n_diff"])
        print(f"  сопоставлено пар отклонённая/оставленная: {n_pairs}")
        print(f"  из них метка РАСХОДИТСЯ: {n_diff}")
        if n_pairs < (n_rej or 0):
            print(f"  ВНИМАНИЕ: не сопоставилось {int((n_rej or 0) - n_pairs)} строк")
        if n_diff == 0:
            print("\n  ВЫВОД: метки при дедупликации не терялись — 0.8582 чист")
        else:
            share = n_diff / max(n_pairs, 1)
            print(f"\n  ВЫВОД: {n_diff} меток потеряно "
                  f"({share:.4f} от пар)")
            print("  это надо назвать в документе: дедупликация по 18 полям")
            print("  отбрасывает строки, чья метка отличается от оставленной")
    except Exception as exc:  # noqa: BLE001
        print(f"  запрос не прошёл: {str(exc)[:160]}")

    # группы с разными метками прямо в raw, по 18 текстовым полям
    try:
        cols = ", ".join(KEY_COLS)
        df = q(eng, f"""
            select count(*) as n_groups from (
                select {cols}
                from raw.churn_source
                group by {cols}
                having count(distinct churn) > 1
            ) t
        """)
        n = int(df["n_groups"].iloc[0])
        print(f"\n  групп по 18 сырым полям с разными метками в raw: {n}")
    except Exception as exc:  # noqa: BLE001
        print(f"  группировка в raw не прошла: {str(exc)[:120]}")


def check_normalized(eng) -> None:
    head_line("4. дубли после нормализации (то, что видит clean.py)")
    try:
        cols = ", ".join(KEY_COLS)
        df = q(eng, f"""
            select count(*) as groups, coalesce(sum(n) - count(*), 0) as extra
            from (
                select count(*) as n
                from cleaned.v_norm
                group by {cols}
                having count(*) > 1
            ) t
        """)
        r = df.iloc[0]
        print(f"групп с дублями: {int(r['groups'])}, лишних строк: {int(r['extra'])}")
        print("  эталон: лишних строк 556 (5630 - 5074)")
        print("  OK" if int(r["extra"]) == 556 else "  НЕ СХОДИТСЯ с 556")
    except Exception as exc:  # noqa: BLE001
        print(f"  представление cleaned.v_norm недоступно: {str(exc)[:100]}")


def check_imputation(eng) -> None:
    head_line("5. day_since_last_order: пропуски и импутация без флага")
    for table, col in (("cleaned.customers", "day_since_last_order"),
                       ("features.customer_features", "day_since_last_order")):
        if not exists(eng, table):
            print(f"  {table}: нет таблицы")
            continue
        try:
            df = q(eng, f"select count(*) as n, count(*) filter (where {col} is null) "
                        f"as n_null from {table}")
            r = df.iloc[0]
            print(f"  {table:<32} строк {int(r['n'])}, NULL {int(r['n_null'])}")
        except Exception as exc:  # noqa: BLE001
            print(f"  {table}: {str(exc)[:80]}")
    try:
        df = q(eng, """
            select count(*) as n from information_schema.columns
             where table_schema = 'features' and table_name = 'customer_features'
        """)
        n = int(df["n"].iloc[0])
        print(f"\n  колонок в features.customer_features: {n} "
              f"(ожидается 39 = customer_id + 37 признаков + load_id)")
    except Exception as exc:  # noqa: BLE001
        print(f"  колонки не посчитались: {str(exc)[:80]}")


def check_mapping(eng) -> None:
    head_line("6. справочник уровней: не склеены ли Phone и Mobile Phone")
    if not exists(eng, "cleaned.category_map"):
        print("  cleaned.category_map отсутствует")
        return
    try:
        df = q(eng, """
            select column_name, value_from, value_to
            from cleaned.category_map
            order by column_name, value_from
        """)
        print(f"строк в справочнике: {len(df)}")
        for col in df["column_name"].unique():
            sub = df[df["column_name"] == col]
            pairs = ", ".join(f"{a}->{b}" for a, b in
                              zip(sub["value_from"], sub["value_to"]))
            print(f"  {col}: {pairs}")
        dev = df[df["column_name"] == "preferred_login_device"]
        if len(dev):
            src = set(dev["value_from"].astype(str))
            print(f"\n  уровней входа всего: {len(src)} {sorted(src)}")
            bad = src & {"Mobile", "Mobile Phone"}
            if {"Mobile", "Mobile Phone"}.issubset(src):
                tgt = dict(zip(dev["value_from"], dev["value_to"]))
                if tgt.get("Mobile") == tgt.get("Mobile Phone"):
                    print("  ПРОБЛЕМА: Mobile и Mobile Phone склеены в один уровень")
                else:
                    print("  OK: Mobile и Mobile Phone ведут в разные уровни")
            if "Phone" in src:
                print("  Phone присутствует отдельно — по документам его не склеивать")
    except Exception as exc:  # noqa: BLE001
        print(f"  справочник не прочитался: {str(exc)[:120]}")


def check_readers() -> None:
    head_line("7. кто читает mart.customer_churn_scores")
    print("TRUNCATE в etl_pipeline опустошает её, а build_features не заполняет.")
    needle = "customer_churn_scores"
    hits = []
    for folder in ("src", "app", "tools", "sql", "tests", "notebooks"):
        base = ROOT / folder
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if not p.is_file() or p.suffix not in {".py", ".sql", ".ipynb", ".md"}:
                continue
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:  # noqa: BLE001
                continue
            if needle in txt:
                for i, line in enumerate(txt.splitlines(), 1):
                    if needle in line:
                        hits.append((p.relative_to(ROOT).as_posix(), i,
                                     line.strip()[:90]))
    if not hits:
        print("  упоминаний в коде нет — опустошение таблицы ни на что не влияет")
    else:
        for path, line_no, snippet in hits[:25]:
            print(f"  {path}:{line_no}  {snippet}")
        if len(hits) > 25:
            print(f"  ... ещё {len(hits) - 25}")


# ------------------------------------------------------------------- main
def main() -> int:
    print("=" * 74)
    print("предполётная проверка ETL — только чтение")
    print("=" * 74)
    same_file = check_file()

    try:
        eng = get_engine()
        with eng.connect():
            pass
        print("\nподключение к базе: OK")
    except Exception as exc:  # noqa: BLE001
        print(f"\nподключение к базе: НЕТ ({str(exc)[:120]})")
        print("  конвейер не запустится, пока база не поднята")
        return 1

    out = check_tables(eng)
    check_lost_labels(eng)
    check_normalized(eng)
    check_imputation(eng)
    check_mapping(eng)
    check_readers()

    head_line("итог")
    populated = bool(out.get("cleaned.customers"))
    print(f"файл:      {'тот самый' if same_file else 'ДРУГОЙ'}")
    print(f"база:      {'с данными' if populated else 'пустая'}")
    print()
    if not same_file:
        print("СТОП: сначала разобраться с файлом — пересборка на другом xlsx")
        print("      даст другие числа, и сверка с 0.8582 потеряет смысл.")
    elif not populated:
        print("можно запускать пересборку: python -m src.etl_pipeline")
        print("она наполнит базу с нуля, сверка пойдёт по трём числам.")
    else:
        print("база populated: перед пересборкой сохранить features_dedup,")
        print("scores.parquet и quality.json — TRUNCATE опустошит таблицу баллов.")
        print("смотри раздел 3: там ответ про потерянные метки.")
    print()
    print("запросы были только на чтение, изменений не внесено")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
