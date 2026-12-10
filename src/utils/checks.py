"""Контрольные проверки: расчёт, запись в БД, вывод таблицы."""
import hashlib
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from src.utils.db import get_engine


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for part in iter(lambda: f.read(chunk), b''):
            h.update(part)
    return h.hexdigest()


def _eq(expected):
    return lambda actual: str(actual) == str(expected)


def _between(lo, hi):
    return lambda actual: lo <= float(actual) <= hi


CHECKS = [
    ('C01', 'Строк в raw',
     'select count(*) from raw.churn_source', '5630', _eq('5630')),
    ('C02', 'sha256 совпадает с аудитом',
     "select coalesce(max(file_sha256), 'нет загрузки') from raw.load_log",
     'db70f1e3...31bd44d',
     lambda a: str(a).lower() == 'db70f1e34bc5326887ea3fb3d2a0854e82c577d55ef3a76fdfb25328631bd44d'),
    ('C03', 'Строк в cleaned',
     'select count(*) from cleaned.customers', '5074', _eq('5074')),
    ('C04', 'Позитивов (churn=1)',
     'select count(*) from cleaned.customers where churn = 1', '841', _eq('841')),
    ('C05', 'Доля оттока',
     'select round(avg(churn)::numeric, 4) from cleaned.customers', '0.1657', _eq('0.1657')),
    ('C06', 'Пропусков в ключе и метке',
     '''select count(*) from cleaned.customers
         where customer_id is null or churn is null''', '0', _eq('0')),
    ('C07', 'cleaned + rejected = raw',
     '''select (select count(*) from cleaned.customers)
              + (select count(*) from cleaned.rows_rejected)''', '5630', _eq('5630')),
    ('C08', 'Доля оттока на плато стажа 0-1',
     'select round(coalesce(avg(churn), 0)::numeric, 4) '
     'from cleaned.customers where tenure <= 1',
     '0.45 .. 0.60', _between(0.45, 0.60)),
    ('C09a', 'Уровней: устройство входа',
     'select count(distinct preferred_login_device) from cleaned.customers', '3', _eq('3')),
    ('C09b', 'Уровней: категория заказа',
     'select count(distinct prefered_order_cat) from cleaned.customers', '5', _eq('5')),
    ('C09c', 'Уровней: способ оплаты',
     'select count(distinct preferred_payment_mode) from cleaned.customers', '5', _eq('5')),
    ('C09d', 'Уровней: семейное положение',
     'select count(distinct marital_status) from cleaned.customers', '3', _eq('3')),
    ('C10', 'Импутированных NULL в features',
     '''select count(*) from features.customer_features
         where tenure is null or city_tier is null or warehouse_to_home is null
            or hour_spend_on_app is null or number_of_device_registered is null
            or satisfaction_score is null or number_of_address is null
            or complain is null or order_amount_hike_fromlast_year is null
            or coupon_used is null or order_count is null
            or day_since_last_order is null or cashback_amount is null''',
     '0', _eq('0')),
    ('C11a', 'Строк в features',
     'select count(*) from features.customer_features', '5074', _eq('5074')),
    ('C11b', 'Версий в snapshot',
     'select count(*) from mart.customer_snapshot', '5074', _eq('5074')),
    ('C12', 'Пересечений версий',
     '''select count(*) - count(distinct customer_id)
         from mart.customer_snapshot''', '0', _eq('0')),
    ('C13a', 'Записей в category_map',
     'select count(*) from cleaned.category_map', '3', _eq('3')),
    ('C13b', 'Признаков в словаре',
     'select count(*) from features.feature_dictionary', '18', _eq('18')),
    ('C13c', 'Кандидатов в Feature Store',
     '''select count(*) from features.feature_dictionary
         where in_feature_store''', '11', _eq('11')),
    ('C14', 'Отклонённых строк',
     'select count(*) from cleaned.rows_rejected', '556', _eq('556')),
    ('C15a', 'One-hot устройства: не больше одной единицы',
     '''select count(*) from features.customer_features
         where (dev_mobile_phone::int + dev_computer::int) > 1''', '0', _eq('0')),
    ('C15b', 'Уровень Phone не теряется',
     '''select count(*) from features.customer_features f
         join cleaned.customers c using (customer_id)
         where c.preferred_login_device = 'Phone'
           and (f.dev_mobile_phone or f.dev_computer)''', '0', _eq('0')),
    ('C16', 'Отток при стаже 22+ отсутствует',
     'select coalesce(sum(churn), 0) from cleaned.customers where tenure >= 22',
     '0', _eq('0')),
    ('C17', 'Строк с NULL в стаже (MNAR, сохранены)',
     'select count(*) from cleaned.customers where tenure is null',
     '231', _eq('231')),
]


def run_checks(engine=None):
    """Считает все проверки, пишет результат в cleaned.quality_checks."""
    eng = engine or get_engine()
    load_id = None
    with eng.connect() as conn:
        row = conn.execute(text(
            'select load_id from raw.load_log order by started_at desc limit 1'
        )).first()
        load_id = row[0] if row else None

    rows = []
    for cid, name, sql, expected, test in CHECKS:
        with eng.connect() as conn:
            actual = conn.execute(text(sql)).scalar()
        passed = bool(test(actual))
        rows.append({'check_id': cid, 'check_name': name,
                     'expected': expected, 'actual': str(actual),
                     'passed': passed})

    if load_id is not None:
        with eng.begin() as conn:
            for r in rows:
                conn.execute(text('''
                    insert into cleaned.quality_checks
                        (load_id, check_id, check_name, expected, actual, passed)
                    values (:lid, :cid, :nm, :exp, :act, :ps)
                    on conflict (load_id, check_id) do update
                       set actual = excluded.actual,
                           passed = excluded.passed,
                           checked_at = now()
                '''), {'lid': load_id, 'cid': r['check_id'], 'nm': r['check_name'],
                       'exp': r['expected'], 'act': r['actual'],
                       'ps': r['passed']})

    return pd.DataFrame(rows)


def print_checks(df):
    print('%-6s %-34s %-14s %-14s %s' % ('ID', 'Проверка', 'Ожидание', 'Факт', 'Итог'))
    print('-' * 80)
    for _, r in df.iterrows():
        print('%-6s %-34s %-14s %-14s %s' % (
            r['check_id'], r['check_name'][:34], r['expected'],
            r['actual'], 'OK' if r['passed'] else 'ПРОВЕРИТЬ'))
    print('-' * 80)
    n_ok = int(df['passed'].sum())
    print('Пройдено: %s из %s — %s' % (
        n_ok, len(df), 'ВСЁ ЗЕЛЁНОЕ' if n_ok == len(df) else 'ЕСТЬ РАСХОЖДЕНИЯ'))