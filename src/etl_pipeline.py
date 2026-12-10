"""Точка входа: xlsx → raw → cleaned → features → mart → проверки.

Запуск из корня проекта:
    python -m src.etl_pipeline
"""
import time

from sqlalchemy import text

from src.data import build_features, clean, load_raw
from src.utils.checks import print_checks, run_checks
from src.utils.db import check_connection, get_engine
from src.utils.config import (
    EXPECTED_CLEANED, EXPECTED_POSITIVES, EXPECTED_RAW,
)

TRUNCATE = """
truncate table
    features.customer_features,
    mart.churn_labels,
    mart.customer_churn_scores,
    mart.customer_snapshot,
    cleaned.customers,
    cleaned.rows_rejected,
    cleaned.rows_flagged,
    cleaned.quality_checks,
    raw.churn_source,
    raw.load_log
restart identity cascade
"""


def main():
    t0 = time.time()
    eng = get_engine()

    ok, msg = check_connection(eng)
    print('подключение: %s' % msg)
    if not ok:
        raise SystemExit('нет соединения с базой — загрузка остановлена')

    print('--- сброс ---')
    with eng.begin() as conn:
        conn.execute(text(TRUNCATE))
    print('таблицы очищены, справочники сохранены')

    print('--- raw ---')
    load_id, n_raw, sha = load_raw.run(engine=eng)

    print('--- cleaned ---')
    n_cl, n_pos, n_rej, n_flg = clean.run(engine=eng)

    print('--- features и mart ---')
    build_features.run(engine=eng)

    print('--- проверки ---')
    df = run_checks(engine=eng)
    print_checks(df)

    print('--- итог ---')
    print('raw %s (ожидается %s)' % (n_raw, EXPECTED_RAW))
    print('cleaned %s (ожидается %s), позитивов %s (ожидается %s)'
          % (n_cl, EXPECTED_CLEANED, n_pos, EXPECTED_POSITIVES))
    if n_raw != EXPECTED_RAW or n_cl != EXPECTED_CLEANED:
        print('ВНИМАНИЕ: число строк расходится с ожиданием — разобрать, не подгонять')
    print('время: %.1f с' % (time.time() - t0))


if __name__ == '__main__':
    main()