-- Provider-specific competition identities and season-level coverage.
-- This is intentionally separate from canonical competitions so multiple
-- providers can describe the same DFIS competition without duplicating it.

create table if not exists public.competition_sources (
    source_id bigint generated always as identity primary key,
    competition_id uuid not null
        references public.competitions(competition_id) on delete cascade,
    provider text not null,
    provider_competition_id text not null,
    provider_competition_name text not null,
    provider_country text,
    season text not null,
    priority_tier text not null default 'extended'
        check (priority_tier in ('core', 'extended')),
    data_tier text not null
        check (data_tier in ('results_only', 'standard_match_data', 'rich_match_data')),
    coverage jsonb not null default '{}'::jsonb
        check (jsonb_typeof(coverage) = 'object'),
    raw_payload jsonb not null default '{}'::jsonb
        check (jsonb_typeof(raw_payload) = 'object'),
    last_synced_at timestamptz not null default now(),
    created_at timestamptz not null default now(),
    constraint competition_sources_provider_identity_unique
        unique (provider, provider_competition_id, season)
);

create index if not exists competition_sources_competition_idx
    on public.competition_sources (competition_id, season);

create index if not exists competition_sources_provider_tier_idx
    on public.competition_sources (provider, priority_tier, data_tier);

alter table public.competition_sources enable row level security;

-- Provider mappings and raw coverage metadata are backend-managed.
-- No anon/authenticated read or write policy is created.
