create schema if not exists feature_store;

create table if not exists feature_store.online_entity (
    customer_id bigint primary key,
    features    jsonb       not null,
    state       jsonb       not null,
    as_of       timestamptz not null,
    version     integer     not null default 1
);

create index if not exists online_entity_as_of_idx
    on feature_store.online_entity (as_of);
