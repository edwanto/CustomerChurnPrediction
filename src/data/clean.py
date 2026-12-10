"""Слой cleaned: нормализация, дедупликация, индикаторы, разметка."""
from sqlalchemy import text

from src.utils.db import get_engine, query_df, run_statements, scalar

KEY_COLS = """
    tenure, preferred_login_device, city_tier, warehouse_to_home,
    preferred_payment_mode, gender, hour_spend_on_app,
    number_of_device_registered, prefered_order_cat, satisfaction_score,
    marital_status, number_of_address, complain,
    order_amount_hike_fromlast_year, coupon_used, order_count,
    day_since_last_order, cashback_amount
"""

VIEW_NORM = """
create or replace view cleaned.v_norm as
select
    r.load_id,
    r.row_num,
    nullif(trim(r.customer_id), '')::bigint                as customer_id,
    nullif(trim(r.churn), '')::smallint                     as churn,
    nullif(trim(r.tenure), '')::smallint                    as tenure,
    coalesce(m1.value_to, nullif(trim(r.preferred_login_device), ''))
                                                            as preferred_login_device,
    nullif(trim(r.city_tier), '')::smallint                 as city_tier,
    nullif(trim(r.warehouse_to_home), '')::smallint         as warehouse_to_home,
    coalesce(m2.value_to, nullif(trim(r.preferred_payment_mode), ''))
                                                            as preferred_payment_mode,
    nullif(trim(r.gender), '')                              as gender,
    nullif(trim(r.hour_spend_on_app), '')::smallint         as hour_spend_on_app,
    nullif(trim(r.number_of_device_registered), '')::smallint
                                                            as number_of_device_registered,
    coalesce(m3.value_to, nullif(trim(r.prefered_order_cat), ''))
                                                            as prefered_order_cat,
    nullif(trim(r.satisfaction_score), '')::smallint        as satisfaction_score,
    nullif(trim(r.marital_status), '')                      as marital_status,
    nullif(trim(r.number_of_address), '')::smallint         as number_of_address,
    nullif(trim(r.complain), '')::smallint                  as complain,
    nullif(trim(r.order_amount_hike_fromlast_year), '')::numeric(5,2)
                                                            as order_amount_hike_fromlast_year,
    nullif(trim(r.coupon_used), '')::smallint               as coupon_used,
    nullif(trim(r.order_count), '')::smallint               as order_count,
    nullif(trim(r.day_since_last_order), '')::smallint      as day_since_last_order,
    nullif(trim(r.cashback_amount), '')::numeric(7,2)       as cashback_amount
from raw.churn_source r
left join cleaned.category_map m1
       on m1.column_name = 'preferred_login_device'
      and m1.value_from = trim(r.preferred_login_device)
left join cleaned.category_map m2
       on m2.column_name = 'preferred_payment_mode'
      and m2.value_from = trim(r.preferred_payment_mode)
left join cleaned.category_map m3
       on m3.column_name = 'prefered_order_cat'
      and m3.value_from = trim(r.prefered_order_cat)
where r.load_id = (select load_id from raw.load_log
                   order by started_at desc limit 1)
"""

VIEW_DEDUP = """
create or replace view cleaned.v_dedup as
select v.*,
       row_number() over (
           partition by {key} order by row_num) as rn,
       min(row_num) over (
           partition by {key}) as kept_row_num
from cleaned.v_norm v
""".format(key=KEY_COLS)


INS_REJECTED = """
insert into cleaned.rows_rejected
    (load_id, source_row_num, customer_id, reason, kept_row_num)
select load_id, row_num, customer_id, 'duplicate', kept_row_num
from cleaned.v_dedup
where rn > 1
"""

INS_CUSTOMERS = """
insert into cleaned.customers (
    customer_id, churn, tenure, preferred_login_device, city_tier,
    warehouse_to_home, preferred_payment_mode, gender, hour_spend_on_app,
    number_of_device_registered, prefered_order_cat, satisfaction_score,
    marital_status, number_of_address, complain,
    order_amount_hike_fromlast_year, coupon_used, order_count,
    day_since_last_order, cashback_amount,
    tenure_is_null, warehouse_to_home_is_null, hour_spend_on_app_is_null,
    order_amount_hike_is_null, coupon_used_is_null, order_count_is_null,
    load_id, source_row_num)
select
    customer_id, churn, tenure, preferred_login_device, city_tier,
    warehouse_to_home, preferred_payment_mode, gender, hour_spend_on_app,
    number_of_device_registered, prefered_order_cat, satisfaction_score,
    marital_status, number_of_address, complain,
    order_amount_hike_fromlast_year, coupon_used, order_count,
    day_since_last_order, cashback_amount,
    (tenure is null), (warehouse_to_home is null), (hour_spend_on_app is null),
    (order_amount_hike_fromlast_year is null), (coupon_used is null),
    (order_count is null),
    load_id, row_num
from cleaned.v_dedup
where rn = 1
"""

INS_FLAGGED = """
insert into cleaned.rows_flagged
    (load_id, source_row_num, customer_id, rule, detail, decision)
select load_id, source_row_num, customer_id, rule, detail, 'retained'
from (
    select load_id, source_row_num, customer_id,
           'cashback_not_positive' as rule,
           'cashback_amount = ' || coalesce(cashback_amount::text, 'null') as detail
    from cleaned.customers where cashback_amount <= 0
    union all
    select load_id, source_row_num, customer_id, 'hour_spend_zero',
           'hour_spend_on_app = 0'
    from cleaned.customers where hour_spend_on_app = 0
    union all
    select load_id, source_row_num, customer_id, 'tenure_over_60',
           'tenure = ' || tenure::text
    from cleaned.customers where tenure > 60
    union all
    select load_id, source_row_num, customer_id, 'warehouse_over_50',
           'warehouse_to_home = ' || warehouse_to_home::text
    from cleaned.customers where warehouse_to_home > 50
    union all
    select load_id, source_row_num, customer_id, 'address_over_15',
           'number_of_address = ' || number_of_address::text
    from cleaned.customers where number_of_address > 15
) t
"""


def diagnostics(engine=None):
    """Сколько дубликатов до и после нормализации — ответ на вопрос о порядке."""
    before = query_df("""
        select count(*) as groups, coalesce(sum(n) - count(*), 0) as extra
        from (
            select count(*) as n
            from raw.churn_source
            group by tenure, preferred_login_device, city_tier, warehouse_to_home,
                     preferred_payment_mode, gender, hour_spend_on_app,
                     number_of_device_registered, prefered_order_cat,
                     satisfaction_score, marital_status, number_of_address,
                     complain, order_amount_hike_fromlast_year, coupon_used,
                     order_count, day_since_last_order, cashback_amount
            having count(*) > 1
        ) t
    """, engine=engine).iloc[0]
    after = query_df("""
        select count(*) as groups, coalesce(sum(n) - count(*), 0) as extra
        from (
            select count(*) as n
            from cleaned.v_norm
            group by {key}
            having count(*) > 1
        ) t
    """.format(key=KEY_COLS), engine=engine).iloc[0]
    return before, after


def run(engine=None):
    eng = engine or get_engine()

    run_statements([VIEW_NORM], engine=eng)
    before, after = diagnostics(eng)
    print('дубликаты до нормализации : групп %s, лишних строк %s'
          % (int(before['groups']), int(before['extra'])))
    print('дубликаты после нормализации: групп %s, лишних строк %s'
          % (int(after['groups']), int(after['extra'])))

    run_statements([VIEW_DEDUP, INS_REJECTED, INS_CUSTOMERS, INS_FLAGGED],
                   engine=eng)

    n = scalar('select count(*) from cleaned.customers', engine=eng)
    pos = scalar('select count(*) from cleaned.customers where churn = 1',
                 engine=eng)
    rej = scalar('select count(*) from cleaned.rows_rejected', engine=eng)
    flg = scalar('select count(*) from cleaned.rows_flagged', engine=eng)
    plateau = query_df("""
        select count(*) as n, round(avg(churn)::numeric, 4) as rate
        from cleaned.customers where tenure <= 1
    """, engine=eng).iloc[0]

    print('cleaned: %s строк, %s позитивов, отклонено %s, помечено %s'
          % (n, pos, rej, flg))
    print('плато стажа 0-1: %s строк, отток %s'
          % (int(plateau['n']), plateau['rate']))
    return n, pos, rej, flg