-- Store compact team averages and one immutable receipt per learned match/team.
create table if not exists public.dfis_team_learning_profiles (
    team_id uuid primary key references public.teams(team_id) on delete cascade,
    matches_observed integer not null default 0 check (matches_observed >= 0),
    goals_for_mean double precision not null default 1.35 check (goals_for_mean >= 0),
    goals_against_mean double precision not null default 1.35 check (goals_against_mean >= 0),
    xg_for_mean double precision check (xg_for_mean >= 0),
    xg_against_mean double precision check (xg_against_mean >= 0),
    xg_matches_observed integer not null default 0 check (xg_matches_observed >= 0),
    team_version bigint not null default 0 check (team_version >= 0),
    last_match_at timestamptz,
    model_version text not null,
    updated_at timestamptz not null default now()
);

create table if not exists public.dfis_team_learning_events (
    match_id uuid not null references public.matches(match_id) on delete restrict,
    team_id uuid not null references public.teams(team_id) on delete restrict,
    team_version bigint not null check (team_version > 0),
    model_version text not null,
    state_before jsonb not null,
    state_after jsonb not null,
    evidence jsonb not null,
    learned_at timestamptz not null default now(),
    primary key (match_id, team_id),
    unique (team_id, team_version)
);

create index if not exists dfis_team_learning_events_team_version_idx
    on public.dfis_team_learning_events (team_id, team_version desc);
create table if not exists public.dfis_team_learning_exclusions (
    match_id uuid primary key references public.matches(match_id) on delete restrict,
    reason text not null,
    recorded_at timestamptz not null default now()
);
alter table public.dfis_team_learning_profiles enable row level security;
alter table public.dfis_team_learning_events enable row level security;
alter table public.dfis_team_learning_exclusions enable row level security;
drop policy if exists "public can read DFIS team learning profiles" on public.dfis_team_learning_profiles;
create policy "public can read DFIS team learning profiles"
    on public.dfis_team_learning_profiles for select to anon, authenticated using (true);

-- Bootstrap compact means and receipts from the already-collected history once.
with valid_facts as (
    select f.match_id, f.team_id, f.kickoff_at, f.goals_for, f.goals_against,
           f.xg_for, f.xg_against, f.side, m.competition_id,
           m.home_score, m.away_score
    from public.dfis_team_match_facts f
    join public.matches m on m.match_id = f.match_id
    where m.status = 'finished'
      and m.home_score is not null and m.away_score is not null
      and f.goals_for is not null and f.goals_against is not null
      and ((f.side = 'home' and f.team_id = m.home_team_id
            and f.goals_for = m.home_score and f.goals_against = m.away_score)
        or (f.side = 'away' and f.team_id = m.away_team_id
            and f.goals_for = m.away_score and f.goals_against = m.home_score))
      and (select count(*) from public.dfis_team_match_facts f2
           where f2.match_id = m.match_id and f2.goals_for is not null
             and f2.goals_against is not null
             and ((f2.side = 'home' and f2.team_id = m.home_team_id
                   and f2.goals_for = m.home_score and f2.goals_against = m.away_score)
               or (f2.side = 'away' and f2.team_id = m.away_team_id
                   and f2.goals_for = m.away_score and f2.goals_against = m.home_score))) = 2
), running as (
    select v.*,
           row_number() over (partition by team_id order by kickoff_at, match_id) as team_version,
           avg(goals_for) over (partition by team_id order by kickoff_at, match_id rows unbounded preceding) as gf_mean,
           avg(goals_against) over (partition by team_id order by kickoff_at, match_id rows unbounded preceding) as ga_mean,
           avg(xg_for) filter (where xg_for is not null and xg_against is not null)
               over (partition by team_id order by kickoff_at, match_id rows unbounded preceding) as xgf_mean,
           avg(xg_against) filter (where xg_for is not null and xg_against is not null)
               over (partition by team_id order by kickoff_at, match_id rows unbounded preceding) as xga_mean,
           count(*) filter (where xg_for is not null and xg_against is not null)
               over (partition by team_id order by kickoff_at, match_id rows unbounded preceding) as xg_count
    from valid_facts v
), latest as (
    select distinct on (team_id) team_id, team_version, kickoff_at,
           gf_mean, ga_mean, xgf_mean, xga_mean, xg_count
    from running order by team_id, kickoff_at desc, match_id desc
)
insert into public.dfis_team_learning_profiles (
    team_id, matches_observed, goals_for_mean, goals_against_mean,
    xg_for_mean, xg_against_mean, xg_matches_observed, team_version,
    last_match_at, model_version
)
select team_id, team_version::integer, gf_mean, ga_mean, xgf_mean, xga_mean,
       xg_count::integer, team_version, kickoff_at, 'dfis-online-v1-bootstrap'
from latest
on conflict (team_id) do nothing;

with valid_facts as (
    select f.match_id, f.team_id, f.kickoff_at, f.goals_for, f.goals_against,
           f.xg_for, f.xg_against, f.side, m.competition_id,
           m.home_score, m.away_score
    from public.dfis_team_match_facts f
    join public.matches m on m.match_id = f.match_id
    where m.status = 'finished'
      and m.home_score is not null and m.away_score is not null
      and f.goals_for is not null and f.goals_against is not null
      and ((f.side = 'home' and f.team_id = m.home_team_id
            and f.goals_for = m.home_score and f.goals_against = m.away_score)
        or (f.side = 'away' and f.team_id = m.away_team_id
            and f.goals_for = m.away_score and f.goals_against = m.home_score))
      and (select count(*) from public.dfis_team_match_facts f2
           where f2.match_id = m.match_id and f2.goals_for is not null
             and f2.goals_against is not null
             and ((f2.side = 'home' and f2.team_id = m.home_team_id
                   and f2.goals_for = m.home_score and f2.goals_against = m.away_score)
               or (f2.side = 'away' and f2.team_id = m.away_team_id
                   and f2.goals_for = m.away_score and f2.goals_against = m.home_score))) = 2
), running as (
    select v.*,
           row_number() over (partition by team_id order by kickoff_at, match_id) as team_version,
           avg(goals_for) over (partition by team_id order by kickoff_at, match_id rows unbounded preceding) as gf_mean,
           avg(goals_against) over (partition by team_id order by kickoff_at, match_id rows unbounded preceding) as ga_mean,
           avg(xg_for) filter (where xg_for is not null and xg_against is not null)
               over (partition by team_id order by kickoff_at, match_id rows unbounded preceding) as xgf_mean,
           avg(xg_against) filter (where xg_for is not null and xg_against is not null)
               over (partition by team_id order by kickoff_at, match_id rows unbounded preceding) as xga_mean,
           count(*) filter (where xg_for is not null and xg_against is not null)
               over (partition by team_id order by kickoff_at, match_id rows unbounded preceding) as xg_count
    from valid_facts v
), state_edges as (
    select r.*,
           lag(gf_mean) over (partition by team_id order by kickoff_at, match_id) as previous_gf_mean,
           lag(ga_mean) over (partition by team_id order by kickoff_at, match_id) as previous_ga_mean,
           lag(xgf_mean) over (partition by team_id order by kickoff_at, match_id) as previous_xgf_mean,
           lag(xga_mean) over (partition by team_id order by kickoff_at, match_id) as previous_xga_mean,
           lag(xg_count) over (partition by team_id order by kickoff_at, match_id) as previous_xg_count
    from running r
)
insert into public.dfis_team_learning_events (
    match_id, team_id, team_version, model_version,
    state_before, state_after, evidence, learned_at
)
select match_id, team_id, team_version, 'dfis-online-v1-bootstrap',
       jsonb_build_object(
          'matches_observed', team_version - 1,
          'goals_for_mean', coalesce(previous_gf_mean, 1.35),
          'goals_against_mean', coalesce(previous_ga_mean, 1.35),
          'xg_for_mean', previous_xgf_mean,
          'xg_against_mean', previous_xga_mean,
          'xg_matches_observed', coalesce(previous_xg_count, 0),
          'team_version', team_version - 1),
       jsonb_build_object('matches_observed', team_version, 'goals_for_mean', gf_mean,
          'goals_against_mean', ga_mean, 'xg_for_mean', xgf_mean,
          'xg_against_mean', xga_mean, 'xg_matches_observed', xg_count,
          'team_version', team_version),
       jsonb_build_object('kickoff_at', kickoff_at, 'side', side,
          'goals_for', goals_for, 'goals_against', goals_against,
          'xg_for', xg_for, 'xg_against', xg_against,
          'competition_id', competition_id, 'bootstrap', true), kickoff_at
from state_edges
on conflict (match_id, team_id) do nothing;

insert into public.dfis_team_strength_states (
    team_id, attack_rating, defense_rating, attack_uncertainty,
    defense_uncertainty, matches_observed, model_version, updated_at
)
select team_id, goals_for_mean, goals_against_mean,
       1.0 / sqrt(greatest(matches_observed, 1)),
       1.0 / sqrt(greatest(matches_observed, 1)),
       matches_observed, model_version, updated_at
from public.dfis_team_learning_profiles p
where not exists (
    select 1 from public.dfis_team_strength_states s where s.team_id = p.team_id
);

create or replace function public.dfis_learn_completed_matches(p_limit integer default 40)
returns jsonb
language plpgsql
security definer
set search_path = public
as $$
declare
    m record;
    home_fact record;
    away_fact record;
    home_profile public.dfis_team_learning_profiles%rowtype;
    away_profile public.dfis_team_learning_profiles%rowtype;
    home_before jsonb;
    away_before jsonb;
    home_alpha double precision;
    away_alpha double precision;
    home_xg_alpha double precision;
    away_xg_alpha double precision;
    learned integer := 0;
    skipped integer := 0;
    remaining integer := 0;
begin
    if p_limit < 1 or p_limit > 200 then
        raise exception 'p_limit must be between 1 and 200';
    end if;

    for m in
        select x.match_id, x.kickoff_at, x.competition_id,
               x.home_team_id, x.away_team_id, x.home_score, x.away_score
        from public.matches x
        where x.status = 'finished' and x.home_score is not null and x.away_score is not null
          and not exists (
              select 1 from public.dfis_team_learning_events e where e.match_id = x.match_id
          )
          and not exists (
              select 1 from public.dfis_team_learning_exclusions q where q.match_id = x.match_id
          )
        order by x.kickoff_at, x.match_id
        limit p_limit
        for update of x skip locked
    loop
        select * into home_fact from public.dfis_team_match_facts f
        where f.match_id = m.match_id and f.team_id = m.home_team_id and f.side = 'home';
        select * into away_fact from public.dfis_team_match_facts f
        where f.match_id = m.match_id and f.team_id = m.away_team_id and f.side = 'away';
        if home_fact.match_id is null or away_fact.match_id is null
           or home_fact.goals_for is distinct from m.home_score
           or home_fact.goals_against is distinct from m.away_score
           or away_fact.goals_for is distinct from m.away_score
           or away_fact.goals_against is distinct from m.home_score then
            skipped := skipped + 1;
            insert into public.dfis_team_learning_exclusions (match_id, reason)
            values (m.match_id, 'finished match lacks two score-consistent team facts')
            on conflict (match_id) do nothing;
            continue;
        end if;

        if m.home_team_id::text < m.away_team_id::text then
            perform pg_advisory_xact_lock(hashtextextended(m.home_team_id::text, 0));
            perform pg_advisory_xact_lock(hashtextextended(m.away_team_id::text, 0));
        else
            perform pg_advisory_xact_lock(hashtextextended(m.away_team_id::text, 0));
            perform pg_advisory_xact_lock(hashtextextended(m.home_team_id::text, 0));
        end if;
        insert into public.dfis_team_learning_profiles (team_id, model_version)
        values (m.home_team_id, 'dfis-online-v1'), (m.away_team_id, 'dfis-online-v1')
        on conflict (team_id) do nothing;
        select * into home_profile from public.dfis_team_learning_profiles
        where team_id = m.home_team_id for update;
        select * into away_profile from public.dfis_team_learning_profiles
        where team_id = m.away_team_id for update;

        home_before := to_jsonb(home_profile);
        away_before := to_jsonb(away_profile);
        -- Exact running means preserve the bootstrapped historical average.
        -- A fixed learning rate would silently turn these into short-term form.
        home_alpha := 1.0 / (home_profile.matches_observed + 1);
        away_alpha := 1.0 / (away_profile.matches_observed + 1);
        home_xg_alpha := 1.0 / (home_profile.xg_matches_observed + 1);
        away_xg_alpha := 1.0 / (away_profile.xg_matches_observed + 1);

        update public.dfis_team_learning_profiles set
            goals_for_mean = goals_for_mean + home_alpha * (home_fact.goals_for - goals_for_mean),
            goals_against_mean = goals_against_mean + home_alpha * (home_fact.goals_against - goals_against_mean),
            xg_for_mean = case when home_fact.xg_for is null or home_fact.xg_against is null then xg_for_mean
                else coalesce(xg_for_mean, home_fact.xg_for) + home_xg_alpha * (home_fact.xg_for - coalesce(xg_for_mean, home_fact.xg_for)) end,
            xg_against_mean = case when home_fact.xg_for is null or home_fact.xg_against is null then xg_against_mean
                else coalesce(xg_against_mean, home_fact.xg_against) + home_xg_alpha * (home_fact.xg_against - coalesce(xg_against_mean, home_fact.xg_against)) end,
            xg_matches_observed = xg_matches_observed + case when home_fact.xg_for is null or home_fact.xg_against is null then 0 else 1 end,
            matches_observed = matches_observed + 1, team_version = team_version + 1,
            last_match_at = m.kickoff_at, model_version = 'dfis-online-v1', updated_at = now()
        where team_id = m.home_team_id returning * into home_profile;
        update public.dfis_team_learning_profiles set
            goals_for_mean = goals_for_mean + away_alpha * (away_fact.goals_for - goals_for_mean),
            goals_against_mean = goals_against_mean + away_alpha * (away_fact.goals_against - goals_against_mean),
            xg_for_mean = case when away_fact.xg_for is null or away_fact.xg_against is null then xg_for_mean
                else coalesce(xg_for_mean, away_fact.xg_for) + away_xg_alpha * (away_fact.xg_for - coalesce(xg_for_mean, away_fact.xg_for)) end,
            xg_against_mean = case when away_fact.xg_for is null or away_fact.xg_against is null then xg_against_mean
                else coalesce(xg_against_mean, away_fact.xg_against) + away_xg_alpha * (away_fact.xg_against - coalesce(xg_against_mean, away_fact.xg_against)) end,
            xg_matches_observed = xg_matches_observed + case when away_fact.xg_for is null or away_fact.xg_against is null then 0 else 1 end,
            matches_observed = matches_observed + 1, team_version = team_version + 1,
            last_match_at = m.kickoff_at, model_version = 'dfis-online-v1', updated_at = now()
        where team_id = m.away_team_id returning * into away_profile;

        insert into public.dfis_team_learning_events values
        (m.match_id, m.home_team_id, home_profile.team_version, 'dfis-online-v1', home_before,
         to_jsonb(home_profile), jsonb_build_object('side','home','goals_for',home_fact.goals_for,
         'goals_against',home_fact.goals_against,'xg_for',home_fact.xg_for,'xg_against',home_fact.xg_against), now()),
        (m.match_id, m.away_team_id, away_profile.team_version, 'dfis-online-v1', away_before,
         to_jsonb(away_profile), jsonb_build_object('side','away','goals_for',away_fact.goals_for,
         'goals_against',away_fact.goals_against,'xg_for',away_fact.xg_for,'xg_against',away_fact.xg_against), now());

        insert into public.dfis_team_strength_states (
            team_id, attack_rating, defense_rating, attack_uncertainty,
            defense_uncertainty, matches_observed, model_version, updated_at
        ) values
        (m.home_team_id, home_profile.goals_for_mean, home_profile.goals_against_mean,
         1.0/sqrt(greatest(home_profile.matches_observed,1)), 1.0/sqrt(greatest(home_profile.matches_observed,1)),
         home_profile.matches_observed, home_profile.model_version, now()),
        (m.away_team_id, away_profile.goals_for_mean, away_profile.goals_against_mean,
         1.0/sqrt(greatest(away_profile.matches_observed,1)), 1.0/sqrt(greatest(away_profile.matches_observed,1)),
         away_profile.matches_observed, away_profile.model_version, now());
        learned := learned + 1;
    end loop;

    select count(*) into remaining from public.matches x
    where x.status = 'finished' and x.home_score is not null and x.away_score is not null
      and not exists (select 1 from public.dfis_team_learning_events e where e.match_id = x.match_id)
      and not exists (select 1 from public.dfis_team_learning_exclusions q where q.match_id = x.match_id);
    -- Invalid matches are recorded above and held out until facts are corrected.
    return jsonb_build_object('applied', learned, 'skipped_invalid', skipped, 'remaining', remaining);
end;
$$;

revoke all on function public.dfis_learn_completed_matches(integer) from public, anon, authenticated;
grant execute on function public.dfis_learn_completed_matches(integer) to service_role;
