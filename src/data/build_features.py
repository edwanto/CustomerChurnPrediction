"""Слой features и mart: импутация, one-hot, метки, история."""
from src.utils.config import ANCHOR_DATE
from src.utils.db import get_engine, run_statements, scalar

UPD_DICTIONARY = """
update features.feature_dictionary d
   set fill_value = m.v
from (
    select 'tenure' as f,
           percentile_cont(0.5) within group (order by tenure) as v
    from cleaned.customers
    union all select 'warehouse_to_home',
           percentile_cont(0.5) within group (order by warehouse_to_home)
    from cleaned.customers
    union all select 'hour_spend_on_app',
           percentile_cont(0.5) within group (order by hour_spend_on_app)
    from cleaned.customers
    union all select 'order_amount_hike_fromlast_year',
           percentile_cont(0.5) within group (order by order_amount_hike_fromlast_year)
    from cleaned.customers
    union all select 'coupon_used',
           percentile_cont(0.5) within group (order by coupon_used)
    from cleaned.customers
    union all select 'order_count',
           percentile_cont(0.5) within group (order by order_count)
    from cleaned.customers
    union all select 'day_since_last_order',
           percentile_cont(0.5) within group (order by day_since_last_order)
    from cleaned.customers
) m
where d.feature_name = m.f
"""

INS_FEATURES = """
insert into features.customer_features (
    customer_id, tenure, city_tier, warehouse_to_home, hour_spend_on_app,
    number_of_device_registered, satisfaction_score, number_of_address, complain,
    order_amount_hike_fromlast_year, coupon_used, order_count, day_since_last_order,
    cashback_amount,
    dev_mobile_phone, dev_computer,
    pay_credit_card, pay_debit_card, pay_e_wallet, pay_upi, pay_cash_on_delivery,
    cat_laptop_accessory, cat_mobile_phone, cat_fashion, cat_grocery, cat_others,
    marital_single, marital_married, marital_divorced,
    gender_male,
    tenure_is_null, warehouse_to_home_is_null, hour_spend_on_app_is_null,
    order_amount_hike_is_null, coupon_used_is_null, order_count_is_null,
    flag_tenure_new, flag_tenure_loyal, load_id)
with m as (
    select
        percentile_cont(0.5) within group (order by tenure) as md_tenure,
        percentile_cont(0.5) within group (order by warehouse_to_home) as md_wh,
        percentile_cont(0.5) within group (order by hour_spend_on_app) as md_hour,
        percentile_cont(0.5) within group (order by order_amount_hike_fromlast_year) as md_hike,
        percentile_cont(0.5) within group (order by coupon_used) as md_coupon,
        percentile_cont(0.5) within group (order by order_count) as md_orders,
        percentile_cont(0.5) within group (order by day_since_last_order) as md_dslo,
        mode() within group (order by preferred_login_device) as mo_ld,
        mode() within group (order by preferred_payment_mode) as mo_pm,
        mode() within group (order by prefered_order_cat) as mo_oc,
        mode() within group (order by marital_status) as mo_ms,
        mode() within group (order by gender) as mo_g
    from cleaned.customers
),
imp as (
    select c.customer_id,
        round(coalesce(c.tenure::double precision, m.md_tenure))::smallint as tenure,
        c.city_tier,
        round(coalesce(c.warehouse_to_home::double precision, m.md_wh))::smallint
                                                as warehouse_to_home,
        round(coalesce(c.hour_spend_on_app::double precision, m.md_hour))::smallint
                                                as hour_spend_on_app,
        c.number_of_device_registered,
        c.satisfaction_score,
        c.number_of_address,
        c.complain,
        coalesce(c.order_amount_hike_fromlast_year,
                 round(m.md_hike::numeric, 2))   as order_amount_hike_fromlast_year,
        round(coalesce(c.coupon_used::double precision, m.md_coupon))::smallint
                                                as coupon_used,
        round(coalesce(c.order_count::double precision, m.md_orders))::smallint
                                                as order_count,
        round(coalesce(c.day_since_last_order::double precision, m.md_dslo))::smallint
                                                as day_since_last_order,
        c.cashback_amount,
        coalesce(c.preferred_login_device, m.mo_ld)  as pld,
        coalesce(c.preferred_payment_mode, m.mo_pm)  as ppm,
        coalesce(c.prefered_order_cat, m.mo_oc)      as poc,
        coalesce(c.marital_status, m.mo_ms)          as mst,
        coalesce(c.gender, m.mo_g)                   as gnd,
        c.tenure_is_null, c.warehouse_to_home_is_null, c.hour_spend_on_app_is_null,
        c.order_amount_hike_is_null, c.coupon_used_is_null, c.order_count_is_null,
        c.flag_tenure_new, c.flag_tenure_loyal, c.load_id
    from cleaned.customers c cross join m
)
select customer_id, tenure, city_tier, warehouse_to_home, hour_spend_on_app,
    number_of_device_registered, satisfaction_score, number_of_address, complain,
    order_amount_hike_fromlast_year, coupon_used, order_count, day_since_last_order,
    cashback_amount,
    (pld = 'Mobile Phone'), (pld = 'Computer'),
    (ppm = 'Credit Card'), (ppm = 'Debit Card'), (ppm = 'E wallet'),
    (ppm = 'UPI'), (ppm = 'Cash on Delivery'),
    (poc = 'Laptop & Accessory'), (poc = 'Mobile Phone'), (poc = 'Fashion'),
    (poc = 'Grocery'), (poc = 'Others'),
    (mst = 'Single'), (mst = 'Married'), (mst = 'Divorced'),
    (gnd = 'Male'),
    tenure_is_null, warehouse_to_home_is_null, hour_spend_on_app_is_null,
    order_amount_hike_is_null, coupon_used_is_null, order_count_is_null,
    flag_tenure_new, flag_tenure_loyal, load_id
from imp
"""

INS_LABELS = """
insert into mart.churn_labels (customer_id, churn, source, load_id)
select customer_id, churn, 'E Commerce Dataset.xlsx', load_id
from cleaned.customers
"""

INS_SNAPSHOT = """
insert into mart.customer_snapshot (
    customer_id, valid_from, valid_to,
    tenure, complain, day_since_last_order, cashback_amount,
    satisfaction_score, number_of_device_registered, warehouse_to_home,
    city_tier, prefered_order_cat, preferred_payment_mode, marital_status,
    churn, load_id)
select customer_id, date '{anchor}', date 'infinity',
    tenure, complain, day_since_last_order, cashback_amount,
    satisfaction_score, number_of_device_registered, warehouse_to_home,
    city_tier, prefered_order_cat, preferred_payment_mode, marital_status,
    churn, load_id
from cleaned.customers
""".format(anchor=ANCHOR_DATE)


def run(engine=None):
    eng = engine or get_engine()
    run_statements([UPD_DICTIONARY, INS_FEATURES, INS_LABELS, INS_SNAPSHOT],
                   engine=eng)
    n_feat = scalar('select count(*) from features.customer_features', engine=eng)
    n_lab = scalar('select count(*) from mart.churn_labels', engine=eng)
    n_snap = scalar('select count(*) from mart.customer_snapshot', engine=eng)
    n_null = scalar("""
        select count(*) from features.customer_features
        where tenure is null or warehouse_to_home is null or coupon_used is null
    """, engine=eng)
    print('features: %s строк, NULL после импутации: %s' % (n_feat, n_null))
    print('mart: меток %s, версий %s' % (n_lab, n_snap))
    return n_feat, n_lab, n_snap