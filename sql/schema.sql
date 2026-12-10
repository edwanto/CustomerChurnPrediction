-- =============================================================================
-- Блок 2. Схема данных проекта «Прогнозирование оттока»
-- Файл: sql/schema.sql
-- СУБД: PostgreSQL 16
--
-- Только DDL: схемы, таблицы, ограничения, индексы.
-- Справочные данные, представления и функции — в sql/layers.sql
-- Проверки качества — в sql/queries.sql
--
-- Порядок запуска: schema.sql -> layers.sql
-- Скрипт разрушающий: drop schema cascade. Пересборка: docker compose down -v
-- =============================================================================

begin;

create extension if not exists btree_gist;

drop schema if exists raw      cascade;
drop schema if exists cleaned  cascade;
drop schema if exists features cascade;
drop schema if exists mart     cascade;

create schema raw;
create schema cleaned;
create schema features;
create schema mart;

comment on schema raw      is 'Слой 1. Источник как есть: все колонки text, исходное написание сохранено';
comment on schema cleaned  is 'Слой 2. Типы приведены, категории нормализованы, дубликаты удалены';
comment on schema features is 'Слой 3. Матрица признаков. Целевой переменной нет';
comment on schema mart     is 'Слой 4. Метки, история клиента, витрина предсказаний';


-- =============================================================================
-- RAW
-- =============================================================================

create table raw.load_log (
    load_id       uuid        primary key,
    started_at    timestamptz not null default now(),
    finished_at   timestamptz,
    source_file   text        not null,
    sheet_name    text        not null,
    file_sha256   text        not null,
    row_count     integer,
    status        text        not null default 'running'
                              check (status in ('running', 'ok', 'failed')),
    note          text
);

comment on table raw.load_log is
    'Журнал загрузок: один прогон — одна строка';

comment on column raw.load_log.file_sha256 is
    'sha256 исходного файла: db70f1e34bc5326887ea3fb3d2a0854e82c577d55ef3a76fdfb25328631bd44d';

comment on column raw.load_log.row_count is
    'Число строк, прочитанных из файла. Ожидается 5630';


-- Все 20 колонок источника хранятся как text намеренно.
-- Приведение типов в raw потеряло бы исходное написание уровней
-- ('Phone' и 'Mobile Phone' — самостоятельные уровни, нормализации не подлежат).
-- Опечатка prefered_order_cat сохранена намеренно: так в источнике и в Data Dict.
create table raw.churn_source (
    load_id                          uuid    not null
                                     references raw.load_log(load_id) on delete cascade,
    row_num                          integer not null,
    customer_id                      text,
    churn                            text,
    tenure                           text,
    preferred_login_device           text,
    city_tier                        text,
    warehouse_to_home                text,
    preferred_payment_mode           text,
    gender                           text,
    hour_spend_on_app                text,
    number_of_device_registered      text,
    prefered_order_cat               text,
    satisfaction_score               text,
    marital_status                   text,
    number_of_address                text,
    complain                         text,
    order_amount_hike_fromlast_year  text,
    coupon_used                      text,
    order_count                      text,
    day_since_last_order             text,
    cashback_amount                  text,
    loaded_at                        timestamptz not null default now(),
    primary key (load_id, row_num)
);

comment on table raw.churn_source is
    'Источник без изменений. 5630 строк, 20 колонок, все text';

comment on column raw.churn_source.row_num is
    'Номер строки в файле (1..5630). Прослеживаемость до cleaned и обратно';


-- =============================================================================
-- CLEANED
-- =============================================================================

create table cleaned.category_map (
    column_name  text not null,
    value_from   text not null,
    value_to     text not null,
    note         text,
    primary key (column_name, value_from)
);

comment on table cleaned.category_map is
    'Правила склейки псевдоуровней. Заполняется в layers.sql, 4 записи';


create table cleaned.customers (
    customer_id                       bigint   primary key,
    churn                             smallint not null check (churn in (0, 1)),

    tenure                            smallint check (tenure between 0 and 61),
    preferred_login_device            text,
    city_tier                         smallint check (city_tier in (1, 2, 3)),
    warehouse_to_home                 smallint,
    preferred_payment_mode            text     check (preferred_payment_mode in
                                              ('Credit Card', 'Debit Card', 'E wallet',
                                               'UPI', 'Cash on Delivery')),
    gender                            text     check (gender in ('Male', 'Female')),
    hour_spend_on_app                 smallint check (hour_spend_on_app between 0 and 5),
    number_of_device_registered       smallint check (number_of_device_registered between 1 and 6),
    prefered_order_cat                text     check (prefered_order_cat in
                                              ('Laptop & Accessory', 'Mobile Phone', 'Fashion',
                                               'Grocery', 'Others')),
    satisfaction_score                smallint check (satisfaction_score between 1 and 5),
    marital_status                    text     check (marital_status in ('Single', 'Married', 'Divorced')),
    number_of_address                 smallint,
    complain                          smallint check (complain in (0, 1)),
    order_amount_hike_fromlast_year   numeric(5,2),
    coupon_used                       smallint,
    order_count                       smallint,
    day_since_last_order              smallint,
    cashback_amount                   numeric(7,2),

    -- Шесть индикаторов пропусков, а не семь.
    -- day_since_last_order индикатора не получает: пропуск не связан с меткой
    -- (критерий Фишера, p = 0.6954). Сама колонка при этом импутируется.
    -- Ставятся ДО импутации, иначе теряется информация о факте пропуска.
    tenure_is_null                    boolean  not null default false,
    warehouse_to_home_is_null         boolean  not null default false,
    hour_spend_on_app_is_null         boolean  not null default false,
    order_amount_hike_is_null         boolean  not null default false,
    coupon_used_is_null               boolean  not null default false,
    order_count_is_null               boolean  not null default false,

    -- Флаги ступеньки стажа: вычисляются, записать вручную нельзя.
    -- coalesce обязателен: при tenure IS NULL сравнение дало бы NULL.
    -- Граница <= 1, а не == 0: плато оттока ~50% занимают значения 0 и 1.
    flag_tenure_new                   boolean  generated always as
                                      (coalesce(tenure <= 1, false)) stored,
    flag_tenure_loyal                 boolean  generated always as
                                      (coalesce(tenure >= 12, false)) stored,

    load_id                           uuid     not null,
    source_row_num                    integer  not null,

    foreign key (load_id, source_row_num)
        references raw.churn_source (load_id, row_num)
);

comment on table cleaned.customers is
    'Рабочий набор: 5074 строки, 841 позитив, доля оттока 0.1657';

comment on column cleaned.customers.tenure_is_null is
    'После импутации различие «стаж 0» (53.5%) и «стаж неизвестен» (30.7%) сохраняется только здесь';


create table cleaned.rows_rejected (
    load_id         uuid    not null,
    source_row_num  integer not null,
    customer_id     bigint,
    reason          text    not null check (reason in ('duplicate')),
    kept_row_num    integer,
    primary key (load_id, source_row_num),
    foreign key (load_id) references raw.load_log(load_id) on delete cascade
);

comment on table cleaned.rows_rejected is
    'Удалённые дубликаты: 556 строк. Оставлена первая строка группы, остальные здесь';


create table cleaned.rows_flagged (
    load_id         uuid    not null,
    source_row_num  integer not null,
    customer_id     bigint,
    rule            text    not null,
    detail          text,
    decision        text    not null default 'retained'
                            check (decision in ('retained', 'rejected')),
    primary key (load_id, source_row_num, rule),
    foreign key (load_id) references raw.load_log(load_id) on delete cascade
);

comment on table cleaned.rows_flagged is
    '14 строк с сомнительными значениями: cashback=0 (4), hour_spend=0 (3), tenure>60 (1), warehouse>50 (2), address>15 (4). Не удалены';


create table cleaned.quality_checks (
    load_id      uuid    not null,
    check_id     text    not null,
    check_name   text    not null,
    expected     text,
    actual       text,
    passed       boolean not null,
    checked_at   timestamptz not null default now(),
    note         text,
    primary key (load_id, check_id),
    foreign key (load_id) references raw.load_log(load_id) on delete cascade
);

comment on table cleaned.quality_checks is
    'Результаты проверок. Отчёт о качестве строится из этой таблицы';

create index ix_cleaned_customers_positive
    on cleaned.customers (customer_id) where churn = 1;

create index ix_cleaned_customers_tenure_new
    on cleaned.customers (flag_tenure_new) where flag_tenure_new;

create index ix_cleaned_customers_tenure
    on cleaned.customers (tenure);


-- =============================================================================
-- FEATURES
-- =============================================================================

-- Матрица признаков. Метки здесь нет физически.
create table features.customer_features (
    customer_id                          bigint primary key,

    tenure                               smallint not null,
    city_tier                            smallint not null,
    warehouse_to_home                    smallint not null,
    hour_spend_on_app                    smallint not null,
    number_of_device_registered          smallint not null,
    satisfaction_score                   smallint not null,
    number_of_address                    smallint not null,
    complain                             smallint not null,
    order_amount_hike_fromlast_year      numeric(5,2) not null,
    coupon_used                          smallint not null,
    order_count                          smallint not null,
    day_since_last_order                 smallint not null,
    cashback_amount                      numeric(7,2) not null,

    dev_mobile_phone                     boolean not null,
    dev_computer                         boolean not null,

    pay_credit_card                      boolean not null,
    pay_debit_card                       boolean not null,
    pay_e_wallet                         boolean not null,
    pay_upi                              boolean not null,
    pay_cash_on_delivery                 boolean not null,

    cat_laptop_accessory                 boolean not null,
    cat_mobile_phone                     boolean not null,
    cat_fashion                          boolean not null,
    cat_grocery                          boolean not null,
    cat_others                           boolean not null,

    marital_single                       boolean not null,
    marital_married                      boolean not null,
    marital_divorced                     boolean not null,

    gender_male                          boolean not null,

    tenure_is_null                       boolean not null,
    warehouse_to_home_is_null            boolean not null,
    hour_spend_on_app_is_null            boolean not null,
    order_amount_hike_is_null            boolean not null,
    coupon_used_is_null                  boolean not null,
    order_count_is_null                  boolean not null,
    flag_tenure_new                      boolean not null,
    flag_tenure_loyal                    boolean not null,

    load_id                              uuid not null
);

comment on table features.customer_features is
    '5074 строки. 13 числовых + 16 one-hot + 6 индикаторов + 2 флага. Метка отсутствует';


create table features.feature_dictionary (
    feature_name     text primary key,
    source_column    text not null,
    feature_type     text not null check (feature_type in ('numeric', 'categorical', 'derived')),
    fill_rule        text,
    fill_value       numeric(10,4),
    univ_auc         numeric(4,3),
    rate_spread      numeric(4,3),
    in_feature_store boolean not null,
    note             text
);

comment on table features.feature_dictionary is
    '18 признаков источника. Заполняется в layers.sql; fill_value дописывается при загрузке';


-- =============================================================================
-- MART
-- =============================================================================

create table mart.churn_labels (
    customer_id  bigint   primary key,
    churn        smallint not null check (churn in (0, 1)),
    source       text     not null default 'E Commerce Dataset.xlsx',
    load_id      uuid     not null
);

comment on table mart.churn_labels is
    '841 позитив из 5074. Физически отдельно от features.customer_features';

create index ix_mart_churn_labels_positive
    on mart.churn_labels (customer_id) where churn = 1;


create table mart.customer_snapshot (
    snapshot_id                  bigserial primary key,
    customer_id                  bigint   not null
                                 references cleaned.customers(customer_id),
    valid_from                   date     not null,
    valid_to                     date     not null default 'infinity',

    tenure                       smallint,
    complain                     smallint,
    day_since_last_order         smallint,
    cashback_amount              numeric(7,2),
    satisfaction_score           smallint,
    number_of_device_registered  smallint,
    warehouse_to_home            smallint,
    city_tier                    smallint,
    prefered_order_cat           text,
    preferred_payment_mode       text,
    marital_status               text,
    churn                        smallint not null check (churn in (0, 1)),

    load_id                      uuid not null,

    check (valid_to > valid_from),

    -- Пересечение версий запрещено на уровне БД
    exclude using gist (
        customer_id with =,
        daterange(valid_from, valid_to) with &&
    ),

    unique (customer_id, valid_from)
);

comment on table mart.customer_snapshot is
    '5074 строки, по одной версии на клиента. valid_to = infinity у открытой версии';

create index ix_mart_snapshot_period
    on mart.customer_snapshot (valid_from, valid_to);

create index ix_mart_snapshot_customer
    on mart.customer_snapshot (customer_id, valid_from desc);


create table mart.customer_churn_scores (
    customer_id    bigint   primary key,
    churn_proba    numeric(6,5) not null check (churn_proba between 0 and 1),
    risk_band      text     not null check (risk_band in ('low', 'medium', 'high')),
    model_version  text     not null,
    scored_at      timestamptz not null default now()
);

comment on table mart.customer_churn_scores is
    'Предсказания модели. Заполняется в блоке 3, структура готова сейчас';

create index ix_mart_scores_band on mart.customer_churn_scores (risk_band);

commit;