-- =============================================================================
-- Блок 2. Справочные данные, представления, функции
-- Файл: sql/layers.sql
-- Запускается ПОСЛЕ schema.sql
-- Идемпотентен: повторный запуск обновляет справочники и пересоздаёт объекты
-- =============================================================================

begin;

-- =============================================================================
-- НОРМАЛИЗАЦИЯ КАТЕГОРИЙ (вердикт I6)
-- Четыре пары уровней означают одно и то же, но записаны по-разному
-- =============================================================================

truncate table cleaned.category_map;

insert into cleaned.category_map (column_name, value_from, value_to, note) values
    ('preferred_payment_mode', 'CC',     'Credit Card',      'аббревиатура'),
    ('preferred_payment_mode', 'COD',    'Cash on Delivery', 'аббревиатура'),
    ('prefered_order_cat',     'Mobile', 'Mobile Phone',     'категория смартфонов');


-- =============================================================================
-- СЛОВАРЬ ПРИЗНАКОВ (18 строк)
-- univ_auc и rate_spread — из аудита, не пересчитываются
-- fill_value дописывается при загрузке: медиана по cleaned.customers
-- in_feature_store: true у 11 кандидатов, false у 7
-- =============================================================================

truncate table features.feature_dictionary;

insert into features.feature_dictionary
    (feature_name, source_column, feature_type, fill_rule, univ_auc, rate_spread, in_feature_store, note) values
    ('tenure',                        'Tenure',                      'numeric',     'median', 0.795, null,  true,  'сильнейший признак, ступенька на 0-1'),
    ('complain',                      'Complain',                    'numeric',     'none',   0.651, null,  true,  'жалоба повышает риск втрое: 10.9% против 31.7%'),
    ('day_since_last_order',          'DaySinceLastOrder',           'numeric',     'median', 0.638, null,  true,  'направление обратное интуиции: ушедшие покупали чаще'),
    ('cashback_amount',               'CashbackAmount',              'numeric',     'none',   0.633, null,  true,  'единственная непрерывная колонка, 2586 значений'),
    ('satisfaction_score',            'SatisfactionScore',           'numeric',     'none',   0.579, null,  true,  'монотонный рост: 11.5% -> 23.8%'),
    ('number_of_device_registered',   'NumberOfDeviceRegistered',    'numeric',     'none',   0.574, null,  true,  'монотонный рост: 9.4% -> 34.6%'),
    ('warehouse_to_home',             'WarehouseToHome',             'numeric',     'median', 0.562, null,  true,  'слабая связь, единица не указана'),
    ('city_tier',                     'CityTier',                    'numeric',     'none',   0.555, null,  true,  'слабая связь, расшифровки уровней нет'),
    ('number_of_address',             'NumberOfAddress',             'numeric',     'none',   0.522, null,  false, 'связи практически нет'),
    ('order_count',                   'OrderCount',                  'numeric',     'median', 0.521, null,  false, 'связи практически нет'),
    ('order_amount_hike_fromlast_year','OrderAmountHikeFromlastYear', 'numeric',     'median', 0.517, null,  false, 'связи практически нет'),
    ('hour_spend_on_app',             'HourSpendOnApp',              'numeric',     'median', 0.512, null,  false, 'шкала усечена на 5'),
    ('coupon_used',                   'CouponUsed',                  'numeric',     'median', 0.506, null,  false, 'связи нет'),
    ('prefered_order_cat',            'PreferedOrderCat',            'categorical', 'mode',   null,  0.227, true,  'смартфоны 27.4%, продукты 4.9%'),
    ('preferred_payment_mode',        'PreferredPaymentMode',        'categorical', 'mode',   null,  0.159, true,  'оплата при получении 24.9%, кредитная карта 14.2%'),
    ('marital_status',                'MaritalStatus',               'categorical', 'mode',   null,  0.152, true,  'разведённые уходят чаще'),
    ('preferred_login_device',        'PreferredLoginDevice',        'categorical', 'mode',   null,  0.098, false, 'размах 0.098 при пороге 0.10'),
    ('gender',                        'Gender',                      'categorical', 'mode',   null,  0.022, false, 'различия почти нет');


-- =============================================================================
-- ПРЕДСТАВЛЕНИЯ
-- =============================================================================

create or replace view cleaned.v_tenure_step as
select tenure,
       count(*)                      as n_customers,
       sum(churn)                    as n_churn,
       round(avg(churn)::numeric, 4) as churn_rate
from cleaned.customers
group by tenure
order by tenure nulls last;

comment on view cleaned.v_tenure_step is
    'Распределение оттока по стажу. Плато 0-1, обрыв на 2, полка 4-10% далее';


create or replace view mart.v_snapshot_integrity as
select count(*)                                      as n_rows,
       count(distinct customer_id)                   as n_customers,
       count(*) - count(distinct customer_id)        as n_extra_versions,
       count(*) filter (where valid_to = 'infinity') as n_open
from mart.customer_snapshot;

comment on view mart.v_snapshot_integrity is
    'Ожидается: n_rows = n_customers = 5074, n_extra_versions = 0, n_open = 5074';


-- =============================================================================
-- ФУНКЦИИ AS-OF ДОСТУПА
-- =============================================================================

-- Полуинтервал [valid_from, valid_to): иначе на границе вернётся две строки
create or replace function mart.fill_history(p_customer_id bigint, p_as_of date)
returns table (
    customer_id                 bigint,
    valid_from                  date,
    valid_to                    date,
    tenure                      smallint,
    complain                    smallint,
    day_since_last_order        smallint,
    cashback_amount             numeric(7,2),
    satisfaction_score          smallint,
    number_of_device_registered smallint,
    warehouse_to_home           smallint,
    city_tier                   smallint,
    prefered_order_cat          text,
    preferred_payment_mode      text,
    marital_status              text,
    churn                       smallint
)
language sql
stable
as $$
    select s.customer_id, s.valid_from, s.valid_to,
           s.tenure, s.complain, s.day_since_last_order, s.cashback_amount,
           s.satisfaction_score, s.number_of_device_registered,
           s.warehouse_to_home, s.city_tier, s.prefered_order_cat,
           s.preferred_payment_mode, s.marital_status, s.churn
    from mart.customer_snapshot s
    where s.customer_id = p_customer_id
      and p_as_of >= s.valid_from
      and p_as_of <  s.valid_to
$$;


create or replace function mart.as_of_snapshot(p_as_of date)
returns table (
    customer_id                 bigint,
    tenure                      smallint,
    complain                    smallint,
    day_since_last_order        smallint,
    cashback_amount             numeric(7,2),
    satisfaction_score          smallint,
    number_of_device_registered smallint,
    warehouse_to_home           smallint,
    city_tier                   smallint,
    prefered_order_cat          text,
    preferred_payment_mode      text,
    marital_status              text,
    churn                       smallint
)
language sql
stable
as $$
    select s.customer_id,
           s.tenure, s.complain, s.day_since_last_order, s.cashback_amount,
           s.satisfaction_score, s.number_of_device_registered,
           s.warehouse_to_home, s.city_tier, s.prefered_order_cat,
           s.preferred_payment_mode, s.marital_status, s.churn
    from mart.customer_snapshot s
    where p_as_of >= s.valid_from
      and p_as_of <  s.valid_to
$$;

commit;

-- Проверка: select count(*) from cleaned.category_map;                  -- 3
--           select count(*) from features.feature_dictionary;           -- 18
--           select count(*) from features.feature_dictionary
--            where in_feature_store;                                    -- 11