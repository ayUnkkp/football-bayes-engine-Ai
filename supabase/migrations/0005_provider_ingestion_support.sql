-- Backend-only identity and provenance tables needed by scheduled multi-source sync.
create table if not exists public.team_aliases (
    alias_id bigint generated always as identity primary key,
    team_id uuid not null references public.teams(team_id) on delete cascade,
    alias text not null,
    normalized_alias text not null,
    source text not null,
    created_at timestamptz not null default now(),
    constraint team_aliases_source_normalized_unique unique (source, normalized_alias)
);

create table if not exists public.match_sources (
    source_id bigint generated always as identity primary key,
    match_id uuid not null references public.matches(match_id) on delete cascade,
    provider text not null,
    provider_match_id text not null,
    raw_competition_name text,
    raw_home_team text not null,
    raw_away_team text not null,
    last_synced_at timestamptz not null default now(),
    constraint match_sources_provider_identity_unique unique (provider, provider_match_id)
);

create index if not exists team_aliases_team_idx on public.team_aliases (team_id);
create index if not exists match_sources_match_idx on public.match_sources (match_id);

alter table public.team_aliases enable row level security;
alter table public.match_sources enable row level security;

-- No public policies: only the trusted backend service role may use these tables.
