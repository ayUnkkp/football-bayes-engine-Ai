-- Public read models. Writes are reserved for the trusted backend service role.
create table if not exists public.dfis_prediction_snapshots (
    id bigint generated always as identity primary key,
    match_id uuid not null references public.matches(match_id) on delete cascade,
    stage_label text not null default 'PRE_MATCH',
    minute integer,
    prob_home double precision not null check (prob_home between 0 and 1),
    prob_draw double precision not null check (prob_draw between 0 and 1),
    prob_away double precision not null check (prob_away between 0 and 1),
    lambda_home double precision check (lambda_home >= 0),
    lambda_away double precision check (lambda_away >= 0),
    score_matrix jsonb not null default '{}'::jsonb,
    model_version text not null,
    created_at timestamptz not null default now(),
    constraint prediction_probabilities_sum_to_one
        check (abs(prob_home + prob_draw + prob_away - 1.0) < 0.000001)
);

create index if not exists dfis_prediction_snapshots_match_created_idx
    on public.dfis_prediction_snapshots (match_id, created_at desc);

create table if not exists public.dfis_team_strength_states (
    id bigint generated always as identity primary key,
    team_id uuid not null references public.teams(team_id) on delete cascade,
    attack_rating double precision not null,
    defense_rating double precision not null,
    attack_uncertainty double precision check (attack_uncertainty >= 0),
    defense_uncertainty double precision check (defense_uncertainty >= 0),
    matches_observed integer not null default 0 check (matches_observed >= 0),
    model_version text not null,
    updated_at timestamptz not null default now()
);

create index if not exists dfis_team_strength_states_team_updated_idx
    on public.dfis_team_strength_states (team_id, updated_at desc);

alter table public.dfis_prediction_snapshots enable row level security;
alter table public.dfis_team_strength_states enable row level security;

drop policy if exists "public can read DFIS prediction snapshots" on public.dfis_prediction_snapshots;
create policy "public can read DFIS prediction snapshots"
    on public.dfis_prediction_snapshots for select to anon, authenticated using (true);

drop policy if exists "public can read DFIS team strength states" on public.dfis_team_strength_states;
create policy "public can read DFIS team strength states"
    on public.dfis_team_strength_states for select to anon, authenticated using (true);

-- No anon/authenticated insert, update, or delete policies are created.
-- Trusted server-side service-role writes bypass RLS.
