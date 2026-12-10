"""Чтение источника и запись в raw."""
import uuid
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from src.utils.checks import sha256_file
from src.utils.config import DATA_FILE, SHEET, SRC_DIR
from src.utils.db import get_engine

COLUMN_MAP = {
    'CustomerID': 'customer_id',
    'Churn': 'churn',
    'Tenure': 'tenure',
    'PreferredLoginDevice': 'preferred_login_device',
    'CityTier': 'city_tier',
    'WarehouseToHome': 'warehouse_to_home',
    'PreferredPaymentMode': 'preferred_payment_mode',
    'Gender': 'gender',
    'HourSpendOnApp': 'hour_spend_on_app',
    'NumberOfDeviceRegistered': 'number_of_device_registered',
    'PreferedOrderCat': 'prefered_order_cat',
    'SatisfactionScore': 'satisfaction_score',
    'MaritalStatus': 'marital_status',
    'NumberOfAddress': 'number_of_address',
    'Complain': 'complain',
    'OrderAmountHikeFromlastYear': 'order_amount_hike_fromlast_year',
    'CouponUsed': 'coupon_used',
    'OrderCount': 'order_count',
    'DaySinceLastOrder': 'day_since_last_order',
    'CashbackAmount': 'cashback_amount',
}

RAW_COLS = list(COLUMN_MAP.values())


def read_source(path=None):
    p = Path(path) if path else SRC_DIR / DATA_FILE
    if not p.exists():
        raise FileNotFoundError('нет файла источника: %s' % p)
    df = pd.read_excel(p, sheet_name=SHEET)
    df = df.rename(columns=COLUMN_MAP)
    missing = [c for c in RAW_COLS if c not in df.columns]
    if missing:
        raise ValueError('в файле нет колонок: %s' % missing)
    return df[RAW_COLS]


def _to_text(v):
    """Значение → текст. Целые float пишутся без .0, иначе каст не пройдёт."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def run(path=None, engine=None):
    """Читает файл, пишет журнал и строки. Возвращает (load_id, n_rows, sha)."""
    eng = engine or get_engine()
    p = Path(path) if path else SRC_DIR / DATA_FILE

    df = read_source(p)
    sha = sha256_file(p)
    load_id = uuid.uuid4()
    n = len(df)

    with eng.begin() as conn:
        conn.execute(text('''
            insert into raw.load_log
                (load_id, source_file, sheet_name, file_sha256, row_count, status)
            values (:lid, :f, :s, :h, :n, 'running')
        '''), {'lid': load_id, 'f': p.name, 's': SHEET, 'h': sha, 'n': n})

    stmt = text('''
        insert into raw.churn_source
            (load_id, row_num, customer_id, churn, tenure,
             preferred_login_device, city_tier, warehouse_to_home,
             preferred_payment_mode, gender, hour_spend_on_app,
             number_of_device_registered, prefered_order_cat, satisfaction_score,
             marital_status, number_of_address, complain,
             order_amount_hike_fromlast_year, coupon_used, order_count,
             day_since_last_order, cashback_amount)
        values
            (:load_id, :row_num, :customer_id, :churn, :tenure,
             :preferred_login_device, :city_tier, :warehouse_to_home,
             :preferred_payment_mode, :gender, :hour_spend_on_app,
             :number_of_device_registered, :prefered_order_cat, :satisfaction_score,
             :marital_status, :number_of_address, :complain,
             :order_amount_hike_fromlast_year, :coupon_used, :order_count,
             :day_since_last_order, :cashback_amount)
    ''')

    records = []
    for i, row in df.iterrows():
        rec = {'load_id': load_id, 'row_num': int(i) + 1}
        for c in RAW_COLS:
            rec[c] = _to_text(row[c])
        records.append(rec)

    with eng.begin() as conn:
        for start in range(0, n, 1000):
            conn.execute(stmt, records[start:start + 1000])

    with eng.begin() as conn:
        conn.execute(text('''
            update raw.load_log
               set status = 'ok', finished_at = now(), row_count = :n
             where load_id = :lid
        '''), {'n': n, 'lid': load_id})

    print('raw: %s строк, sha256 %s' % (n, sha[:12] + '...'))
    return load_id, n, sha