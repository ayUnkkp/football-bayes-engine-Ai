-- Stable, provider-aware match inputs for rolling Bayesian/team-strength updates.
create table if not exists public.dfis_team_match_facts (
    match_id uuid not null references public.matches(match_id) on delete cascade,
    team_id uuid not null references public.teams(team_id) on delete cascade,
    competition_id uuid not null references public.competitions(competition_id) on delete cascade,
    kickoff_at timestamptz not null,
    side text not null check (side in ('home', 'away')),
    goals_for integer check (goals_for >= 0),
    goals_against integer check (goals_against >= 0),
    xg_for double precision check (xg_for >= 0),
    xg_against double precision check (xg_against >= 0),
    statistics jsonb not null default '{}'::jsonb,
    field_provenance jsonb not null default '{}'::jsonb,
    updated_at timestamptz not null default now(),
    primary key (match_id, team_id)
);

create index if not exists dfis_team_match_facts_team_time_idx
    on public.dfis_team_match_facts (team_id, kickoff_at desc);
create index if not exists dfis_team_match_facts_competition_time_idx
    on public.dfis_team_match_facts (competition_id, kickoff_at desc);

create table if not exists public.dfis_match_collection_state (
    match_id uuid not null references public.matches(match_id) on delete cascade,
    provider text not null,
    task text not null,
    status text not null check (status in ('collected', 'retry')),
    fields_collected jsonb not null default '[]'::jsonb,
    attempted_at timestamptz not null default now(),
    completed_at timestamptz,
    last_error text,
    primary key (match_id, provider, task)
);

create table if not exists public.dfis_history_sync_cursors (
    competition_slug text primary key,
    next_month date not null,
    updated_at timestamptz not null default now()
);

create index if not exists dfis_match_collection_state_status_idx
    on public.dfis_match_collection_state (provider, task, status, attempted_at);

alter table public.dfis_team_match_facts enable row level security;
alter table public.dfis_match_collection_state enable row level security;
alter table public.dfis_history_sync_cursors enable row level security;
-- No public policies. The backend service role owns ingestion and model updates.
