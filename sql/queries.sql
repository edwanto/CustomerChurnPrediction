-- =============================================================================
-- Блок 2. Контрольные проверки данных
-- Файл: sql/queries.sql
-- Автономный запуск, без Python:
--   docker compose cp .\sql\queries.sql db:/tmp/queries.sql
--   docker compose exec db psql -U churn -d churn -f /tmp/queries.sql
-- Ожидается: 24 из 24, ВСЁ ЗЕЛЁНОЕ
-- =============================================================================

\pset pager off
\pset border 2

\echo ''
\echo '=== Контрольные проверки: raw → cleaned → features → mart ==='
\echo ''

with c (id, name, expected, actual, ok) as (

    -- raw -----------------------------------------------------------------
    select 'C01', 'Строк в raw', '5630',
           (select count(*)::text from raw.churn_source),
           (select count(*) from raw.churn_source) = 5630
    union all
    select 'C02', 'sha256 совпадает с аудитом', 'db70f1e3...31bd44d',
           left(coalesce((select max(file_sha256) from raw.load_log), 'нет'), 10) || '...',
           (select max(file_sha256) from raw.load_log) =
           'db70f1e34bc5326887ea3fb3d2a0854e82c577d55ef3a76fdfb25328631bd44d'

    -- cleaned -------------------------------------------------------------
    union all
    select 'C03', 'Строк в cleaned', '5074',
           (select count(*)::text from cleaned.customers),
           (select count(*) from cleaned.customers) = 5074
    union all
    select 'C04', 'Позитивов (churn = 1)', '841',
           (select count(*)::text from cleaned.customers where churn = 1),
           (select count(*) from cleaned.customers where churn = 1) = 841
    union all
    select 'C05', 'Доля оттока', '0.1657',
           (select round(avg(churn)::numeric, 4)::text from cleaned.customers),
           (select round(avg(churn)::numeric, 4) from cleaned.customers) = 0.1657
    union all
    select 'C06', 'Пропусков в ключе и метке', '0',
           (select count(*)::text from cleaned.customers
             where customer_id is null or churn is null),
           (select count(*) from cleaned.customers
             where customer_id is null or churn is null) = 0
    union all
    select 'C07', 'cleaned + rejected = raw', '5630',
           ((select count(*) from cleaned.customers)
          + (select count(*) from cleaned.rows_rejected))::text,
           (select count(*) from cleaned.customers)
         + (select count(*) from cleaned.rows_rejected) = 5630
    union all
    select 'C08', 'Доля оттока на плато стажа 0-1', '0.45 .. 0.60',
           (select round(coalesce(avg(churn), 0)::numeric, 4)::text
              from cleaned.customers where tenure <= 1),
           (select coalesce(avg(churn), 0) from cleaned.customers
             where tenure <= 1) between 0.45 and 0.60

    -- уровни категорий ----------------------------------------------------
    union all
    select 'C09a', 'Уровней: устройство входа', '3',
           (select count(distinct preferred_login_device)::text
              from cleaned.customers),
           (select count(distinct preferred_login_device)
              from cleaned.customers) = 3
    union all
    select 'C09b', 'Уровней: категория заказа', '5',
           (select count(distinct prefered_order_cat)::text
              from cleaned.customers),
           (select count(distinct prefered_order_cat)
              from cleaned.customers) = 5
    union all
    select 'C09c', 'Уровней: способ оплаты', '5',
           (select count(distinct preferred_payment_mode)::text
              from cleaned.customers),
           (select count(distinct preferred_payment_mode)
              from cleaned.customers) = 5
    union all
    select 'C09d', 'Уровней: семейное положение', '3',
           (select count(distinct marital_status)::text from cleaned.customers),
           (select count(distinct marital_status)
              from cleaned.customers) = 3

    -- features ------------------------------------------------------------
    union all
    select 'C10', 'Импутированных NULL в features', '0',
           (select count(*)::text from features.customer_features
             where tenure is null or city_tier is null
                or warehouse_to_home is null or hour_spend_on_app is null
                or number_of_device_registered is null
                or satisfaction_score is null or number_of_address is null
                or complain is null
                or order_amount_hike_fromlast_year is null
                or coupon_used is null or order_count is null
                or day_since_last_order is null or cashback_amount is null),
           (select count(*) from features.customer_features
             where tenure is null or city_tier is null
                or warehouse_to_home is null or hour_spend_on_app is null
                or number_of_device_registered is null
                or satisfaction_score is null or number_of_address is null
                or complain is null
                or order_amount_hike_fromlast_year is null
                or coupon_used is null or order_count is null
                or day_since_last_order is null or cashback_amount is null) = 0
    union all
    select 'C11a', 'Строк в features', '5074',
           (select count(*)::text from features.customer_features),
           (select count(*) from features.customer_features) = 5074

    -- mart ---------------------------------------------------------------
    union all
    select 'C11b', 'Версий в snapshot', '5074',
           (select count(*)::text from mart.customer_snapshot),
           (select count(*) from mart.customer_snapshot) = 5074
    union all
    select 'C12', 'Пересечений версий', '0',
           (select (count(*) - count(distinct customer_id))::text
              from mart.customer_snapshot),
           (select count(*) - count(distinct customer_id)
              from mart.customer_snapshot) = 0

    -- справочники --------------------------------------------------------
    union all
    select 'C13a', 'Записей в category_map', '3',
           (select count(*)::text from cleaned.category_map),
           (select count(*) from cleaned.category_map) = 3
    union all
    select 'C13b', 'Признаков в словаре', '18',
           (select count(*)::text from features.feature_dictionary),
           (select count(*) from features.feature_dictionary) = 18
    union all
    select 'C13c', 'Кандидатов в Feature Store', '11',
           (select count(*)::text from features.feature_dictionary
             where in_feature_store),
           (select count(*) from features.feature_dictionary
             where in_feature_store) = 11
    union all
    select 'C14', 'Отклонённых строк', '556',
           (select count(*)::text from cleaned.rows_rejected),
           (select count(*) from cleaned.rows_rejected) = 556

    -- целостность one-hot ------------------------------------------------
    union all
    select 'C15a', 'One-hot устройства: не больше одной единицы', '0',
           (select count(*)::text from features.customer_features
             where (dev_mobile_phone::int + dev_computer::int) > 1),
           (select count(*) from features.customer_features
             where (dev_mobile_phone::int + dev_computer::int) > 1) = 0
    union all
    select 'C15b', 'Уровень Phone не теряется', '0',
           (select count(*)::text
              from features.customer_features f
              join cleaned.customers c using (customer_id)
             where c.preferred_login_device = 'Phone'
               and (f.dev_mobile_phone or f.dev_computer)),
           (select count(*) from features.customer_features f
              join cleaned.customers c using (customer_id)
             where c.preferred_login_device = 'Phone'
               and (f.dev_mobile_phone or f.dev_computer)) = 0
    union all
    select 'C16', 'Отток при стаже 22+ отсутствует', '0',
           (select coalesce(sum(churn), 0)::text from cleaned.customers
             where tenure >= 22),
           (select coalesce(sum(churn), 0) from cleaned.customers
             where tenure >= 22) = 0
    union all
    select 'C17', 'Строк с NULL в стаже (MNAR, сохранены)', '231',
           (select count(*)::text from cleaned.customers
             where tenure is null),
           (select count(*) from cleaned.customers
             where tenure is null) = 231
)
select * from (
    select id                        as "ID",
           name                      as "Проверка",
           expected                  as "Ожидание",
           actual                    as "Факт",
           case when ok then 'OK' else 'ПРОВЕРИТЬ' end as "Итог"
    from c
    union all
    select 'ИТОГО',
           'проверок пройдено',
           count(*)::text,
           (count(*) filter (where ok))::text || ' из ' || count(*)::text,
           case when count(*) filter (where ok) = count(*)
                then 'ВСЁ ЗЕЛЁНОЕ' else 'ЕСТЬ РАСХОЖДЕНИЯ' end
    from c
) t
order by case when t."ID" = 'ИТОГО' then 1 else 0 end, t."ID";

\echo ''
\echo '=== Распределение оттока по стажу ==='
\echo ''

select tenure,
       count(*)                      as "Клиентов",
       sum(churn)                    as "Ушло",
       round(avg(churn)::numeric, 4) as "Доля оттока"
from cleaned.customers
group by tenure
order by tenure nulls last;

\echo ''
\echo '=== Уровни устройства входа и отток ==='
\echo ''

select preferred_login_device                    as "Устройство",
       count(*)                                  as "Клиентов",
       round(avg(churn)::numeric, 4)             as "Доля оттока",
       round(avg(tenure::numeric), 2)            as "Ср. стаж",
       round(avg(order_count::numeric), 2)       as "Ср. заказов"
from cleaned.customers
group by 1
order by 2 desc;

\echo ''
\echo '=== Отклонённые строки ==='
\echo ''

select reason            as "Причина",
       count(*)          as "Строк"
from cleaned.rows_rejected
group by 1
order by 2 desc;