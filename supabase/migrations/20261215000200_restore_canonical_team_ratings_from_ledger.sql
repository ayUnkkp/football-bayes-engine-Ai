-- Recovery and completion pass for canonical team ratings.
-- This migration is safe to re-run: it only coalesces aliases into canonical
-- names and never deletes a row whose name is already canonical.

WITH reviewed_aliases(alias, canonical_name) AS (VALUES
    ('Ath Madrid', 'Atlético Madrid'),
    ('Barça', 'Barcelona'),
    ('FC Barcelona', 'Barcelona'),
    ('Bayern', 'Bayern Munich'),
    ('FC Bayern München', 'Bayern Munich'),
    ('PAE AEK', 'AEK Athens'),
    ('Feyenoord', 'Feyenoord Rotterdam'),
    ('Viking', 'Viking FK'),
    ('Slavia Praha', 'Slavia Prague')
)
INSERT INTO public.team_aliases(team_id, alias, normalized_alias, source)
SELECT team.team_id, reviewed.alias, lower(reviewed.alias), 'dfis_identity_registry'
FROM reviewed_aliases reviewed
JOIN public.teams team
  ON lower(team.canonical_name) = lower(reviewed.canonical_name)
ON CONFLICT (source, normalized_alias) DO UPDATE SET
    team_id = EXCLUDED.team_id,
    alias = EXCLUDED.alias;

-- Rehydrate the latest persisted rating state for each club from the atomic
-- learning ledger. These snapshots contain the complete post-match rating
-- values, including accumulated sample counts.
WITH ledger_sides AS (
    SELECT learned_at, home_team AS raw_team, home_rating_after AS rating_after
    FROM public.match_learning_ledger
    UNION ALL
    SELECT learned_at, away_team AS raw_team, away_rating_after AS rating_after
    FROM public.match_learning_ledger
), mapped AS (
    SELECT l.learned_at, l.raw_team, l.rating_after,
           CASE
             WHEN resolved.team_count = 1 THEN resolved.canonical_name
             WHEN direct.canonical_name IS NOT NULL THEN direct.canonical_name
             ELSE l.raw_team
           END AS canonical_team
    FROM ledger_sides l
    LEFT JOIN LATERAL (
        SELECT count(DISTINCT t.team_id) AS team_count,
               (array_agg(DISTINCT t.canonical_name))[1] AS canonical_name
        FROM public.team_aliases a
        JOIN public.teams t ON t.team_id = a.team_id
        WHERE lower(a.alias) = lower(l.raw_team)
           OR lower(a.normalized_alias) = lower(l.raw_team)
    ) resolved ON true
    LEFT JOIN public.teams direct
      ON lower(direct.canonical_name) = lower(l.raw_team)
), latest AS (
    SELECT DISTINCT ON (canonical_team)
           canonical_team,
           rating_after->>'league' AS league,
           (rating_after->>'attack_strength')::double precision AS attack_strength,
           (rating_after->>'defense_weakness')::double precision AS defense_weakness,
           COALESCE((rating_after->>'matches_learned')::integer, 0) AS matches_learned,
           COALESCE((rating_after->>'updated_at')::timestamptz, learned_at) AS updated_at
    FROM mapped
    WHERE canonical_team IS NOT NULL
      AND rating_after ? 'attack_strength'
      AND rating_after ? 'defense_weakness'
    ORDER BY canonical_team, learned_at DESC
)
INSERT INTO public.team_ratings
    (team_name, league, attack_strength, defense_weakness, matches_learned, updated_at)
SELECT canonical_team, league, attack_strength, defense_weakness, matches_learned, updated_at
FROM latest
ON CONFLICT (team_name) DO UPDATE SET
    league = EXCLUDED.league,
    attack_strength = EXCLUDED.attack_strength,
    defense_weakness = EXCLUDED.defense_weakness,
    matches_learned = EXCLUDED.matches_learned,
    updated_at = EXCLUDED.updated_at;

-- Build a fail-closed alias crosswalk from all registered provider spellings.
CREATE TEMP TABLE _dfis_identity_aliases (
    alias text PRIMARY KEY,
    canonical_name text NOT NULL
) ON COMMIT DROP;

WITH alias_candidates AS (
    SELECT lower(trim(candidate.alias)) AS alias_key,
           min(trim(candidate.alias)) AS alias,
           min(team.canonical_name) AS canonical_name
    FROM public.team_aliases registered
    JOIN public.teams team ON team.team_id = registered.team_id
    CROSS JOIN LATERAL (VALUES (registered.alias), (registered.normalized_alias)) candidate(alias)
    WHERE candidate.alias IS NOT NULL AND trim(candidate.alias) <> ''
    GROUP BY lower(trim(candidate.alias))
    HAVING count(DISTINCT team.canonical_name) = 1
)
INSERT INTO _dfis_identity_aliases(alias, canonical_name)
SELECT alias, canonical_name FROM alias_candidates
ON CONFLICT (alias) DO NOTHING;

-- Coalesce all name-keyed ratings. Crucially, a canonical row is retained:
-- only rows whose stored name differs from the resolved canonical name are deleted.
CREATE TEMP TABLE _dfis_merged_team_ratings ON COMMIT DROP AS
SELECT
    COALESCE(alias_map.canonical_name, rating.team_name) AS team_name,
    MAX(rating.league) AS league,
    SUM(rating.attack_strength * GREATEST(rating.matches_learned, 1)) /
        NULLIF(SUM(GREATEST(rating.matches_learned, 1)), 0) AS attack_strength,
    SUM(rating.defense_weakness * GREATEST(rating.matches_learned, 1)) /
        NULLIF(SUM(GREATEST(rating.matches_learned, 1)), 0) AS defense_weakness,
    SUM(rating.matches_learned)::integer AS matches_learned,
    MAX(rating.updated_at) AS updated_at
FROM public.team_ratings rating
LEFT JOIN _dfis_identity_aliases alias_map
  ON lower(rating.team_name) = lower(alias_map.alias)
GROUP BY COALESCE(alias_map.canonical_name, rating.team_name);

INSERT INTO public.team_ratings
    (team_name, league, attack_strength, defense_weakness, matches_learned, updated_at)
SELECT team_name, league, attack_strength, defense_weakness, matches_learned, updated_at
FROM _dfis_merged_team_ratings
ON CONFLICT (team_name) DO UPDATE SET
    league = COALESCE(EXCLUDED.league, public.team_ratings.league),
    attack_strength = EXCLUDED.attack_strength,
    defense_weakness = EXCLUDED.defense_weakness,
    matches_learned = EXCLUDED.matches_learned,
    updated_at = GREATEST(public.team_ratings.updated_at, EXCLUDED.updated_at);

DELETE FROM public.team_ratings rating
USING _dfis_identity_aliases alias_map
WHERE lower(rating.team_name) = lower(alias_map.alias)
  AND lower(rating.team_name) <> lower(alias_map.canonical_name);

-- The unused legacy prior table is also canonicalized by moment-matching
-- equally weighted distributions, preserving between-name uncertainty.
CREATE TEMP TABLE _dfis_merged_team_priors ON COMMIT DROP AS
SELECT
    COALESCE(alias_map.canonical_name, prior.team_name) AS team_name,
    AVG(prior.attack_mean) AS attack_mean,
    GREATEST(0.000001, AVG(prior.attack_var + prior.attack_mean * prior.attack_mean)
        - AVG(prior.attack_mean) * AVG(prior.attack_mean)) AS attack_var,
    AVG(prior.defense_mean) AS defense_mean,
    GREATEST(0.000001, AVG(prior.defense_var + prior.defense_mean * prior.defense_mean)
        - AVG(prior.defense_mean) * AVG(prior.defense_mean)) AS defense_var,
    MAX(prior.updated_at) AS updated_at,
    AVG(prior.lat) AS lat,
    AVG(prior.lon) AS lon
FROM public.team_bayesian_priors prior
LEFT JOIN _dfis_identity_aliases alias_map
  ON lower(prior.team_name) = lower(alias_map.alias)
GROUP BY COALESCE(alias_map.canonical_name, prior.team_name);

INSERT INTO public.team_bayesian_priors
    (team_name, attack_mean, attack_var, defense_mean, defense_var, updated_at, lat, lon)
SELECT team_name, attack_mean, attack_var, defense_mean, defense_var, updated_at, lat, lon
FROM _dfis_merged_team_priors
ON CONFLICT (team_name) DO UPDATE SET
    attack_mean = EXCLUDED.attack_mean,
    attack_var = EXCLUDED.attack_var,
    defense_mean = EXCLUDED.defense_mean,
    defense_var = EXCLUDED.defense_var,
    updated_at = GREATEST(public.team_bayesian_priors.updated_at, EXCLUDED.updated_at),
    lat = COALESCE(EXCLUDED.lat, public.team_bayesian_priors.lat),
    lon = COALESCE(EXCLUDED.lon, public.team_bayesian_priors.lon);

DELETE FROM public.team_bayesian_priors prior
USING _dfis_identity_aliases alias_map
WHERE lower(prior.team_name) = lower(alias_map.alias)
  AND lower(prior.team_name) <> lower(alias_map.canonical_name);
