-- Automatic, namespace-scoped provider identities and dated domestic-tier memberships.
-- No existing team, rating, match, or learning rows are rewritten by this migration.

alter table public.teams
    add column if not exists identity_status text not null default 'verified';

do $$
begin
    if not exists (
        select 1
        from pg_constraint
        where conrelid = 'public.teams'::regclass
          and conname = 'teams_identity_status_check'
    ) then
        alter table public.teams
            add constraint teams_identity_status_check
            check (identity_status in ('verified', 'provisional', 'review_required'));
    end if;
end
$$;

create table if not exists public.provider_team_identities (
    provider text not null,
    namespace text not null,
    provider_team_id text not null,
    team_id uuid not null references public.teams(team_id) on update cascade on delete restrict,
    observed_name text not null,
    identity_method text not null,
    first_seen_at timestamptz not null default now(),
    last_seen_at timestamptz not null default now(),
    constraint provider_team_identities_pkey
        primary key (provider, namespace, provider_team_id),
    constraint provider_team_identities_identity_method_check
        check (identity_method in (
            'canonical_existing', 'verified_alias', 'provisional_name',
            'provider_id_confirmed'
        ))
);

create index if not exists provider_team_identities_team_idx
    on public.provider_team_identities(team_id);

create table if not exists public.team_season_memberships (
    membership_id uuid primary key default gen_random_uuid(),
    team_id uuid not null references public.teams(team_id) on update cascade on delete restrict,
    provider text not null,
    namespace text not null,
    season text not null,
    tier_key text not null,
    source text not null,
    valid_from date not null,
    valid_to date not null,
    observed_at timestamptz not null default now(),
    constraint team_season_memberships_valid_range_check
        check (valid_to >= valid_from),
    constraint team_season_memberships_provider_identity_unique
        unique (team_id, provider, namespace, season)
);

create index if not exists team_season_memberships_current_lookup_idx
    on public.team_season_memberships(team_id, season, observed_at desc);

alter table public.provider_team_identities enable row level security;
alter table public.team_season_memberships enable row level security;

revoke all on public.provider_team_identities from anon, authenticated;
revoke all on public.team_season_memberships from anon, authenticated;
grant all on public.provider_team_identities to service_role;
grant all on public.team_season_memberships to service_role;

notify pgrst, 'reload schema';
