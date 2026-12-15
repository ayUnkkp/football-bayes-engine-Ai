-- Canonicalize confirmed duplicate club entities while preserving raw match labels.
-- Provider spellings remain available in team_aliases and team_identity_redirects.

CREATE TABLE IF NOT EXISTS public.team_identity_redirects (
    retired_team_id uuid PRIMARY KEY,
    canonical_team_id uuid NOT NULL REFERENCES public.teams(team_id) ON DELETE RESTRICT,
    retired_name text NOT NULL,
    canonical_name text NOT NULL,
    merged_at timestamptz NOT NULL DEFAULT now()
);
ALTER TABLE public.team_identity_redirects ENABLE ROW LEVEL SECURITY;

CREATE TEMP TABLE _dfis_team_merge_pairs (
    old_name text PRIMARY KEY,
    canonical_name text NOT NULL
) ON COMMIT DROP;

INSERT INTO _dfis_team_merge_pairs(old_name, canonical_name) VALUES
    ('Union Berlin', '1. FC Union Berlin'),
    ('Auxerre', 'AJ Auxerre'),
    ('Ath Bilbao', 'Athletic Club'),
    ('Atl. Madrid', 'Atlético Madrid'),
    ('Dortmund', 'Borussia Dortmund'),
    ('B. Monchengladbach', 'Borussia Mönchengladbach'),
    ('Brighton', 'Brighton & Hove Albion'),
    ('Barça', 'Barcelona'),
    ('FC Barcelona', 'Barcelona'),
    ('Bayern', 'Bayern Munich'),
    ('FC Bayern München', 'Bayern Munich'),
    ('FC Koln', 'FC Cologne'),
    ('Hamburg SV', 'Hamburger SV'),
    ('Internazionale', 'Inter'),
    ('Ipswich', 'Ipswich Town'),
    ('Leeds', 'Leeds United'),
    ('Luton', 'Luton Town'),
    ('Manchester Utd', 'Manchester United'),
    ('Newcastle', 'Newcastle United'),
    ('Nottingham', 'Nottingham Forest'),
    ('PSG', 'Paris Saint-Germain'),
    ('Betis', 'Real Betis'),
    ('Paderborn', 'SC Paderborn 07'),
    ('Rennes', 'Stade Rennais'),
    ('Tottenham', 'Tottenham Hotspur'),
    ('Hoffenheim', 'TSG Hoffenheim'),
    ('Stuttgart', 'VfB Stuttgart'),
    ('West Ham', 'West Ham United'),
    ('Wolves', 'Wolverhampton Wanderers');

DO $$
DECLARE
    rec record;
BEGIN
    FOR rec IN
        SELECT p.old_name, p.canonical_name,
               old_team.team_id AS old_id,
               canonical_team.team_id AS canonical_id,
               old_team.country AS old_country
        FROM _dfis_team_merge_pairs p
        JOIN public.teams old_team
          ON lower(old_team.canonical_name) = lower(p.old_name)
        JOIN public.teams canonical_team
          ON lower(canonical_team.canonical_name) = lower(p.canonical_name)
        WHERE old_team.team_id <> canonical_team.team_id
    LOOP
        INSERT INTO public.team_identity_redirects
            (retired_team_id, canonical_team_id, retired_name, canonical_name)
        VALUES (rec.old_id, rec.canonical_id, rec.old_name, rec.canonical_name)
        ON CONFLICT (retired_team_id) DO UPDATE SET
            canonical_team_id = EXCLUDED.canonical_team_id,
            retired_name = EXCLUDED.retired_name,
            canonical_name = EXCLUDED.canonical_name;

        UPDATE public.teams
        SET country = COALESCE(country, rec.old_country)
        WHERE team_id = rec.canonical_id;

        -- Remove alias collisions before moving aliases to the surviving entity.
        DELETE FROM public.team_aliases duplicate_alias
        USING public.team_aliases canonical_alias
        WHERE duplicate_alias.team_id = rec.old_id
          AND canonical_alias.team_id = rec.canonical_id
          AND duplicate_alias.source = canonical_alias.source
          AND duplicate_alias.normalized_alias = canonical_alias.normalized_alias;

        UPDATE public.team_aliases
        SET team_id = rec.canonical_id
        WHERE team_id = rec.old_id;

        -- Move all normalized match references before deleting the retired team.
        UPDATE public.matches
        SET home_team_id = rec.canonical_id
        WHERE home_team_id = rec.old_id;

        UPDATE public.matches
        SET away_team_id = rec.canonical_id
        WHERE away_team_id = rec.old_id;

        UPDATE public.dfis_team_match_facts
        SET team_id = rec.canonical_id
        WHERE team_id = rec.old_id;

        UPDATE public.dfis_team_strength_states
        SET team_id = rec.canonical_id
        WHERE team_id = rec.old_id;

        INSERT INTO public.team_aliases(team_id, alias, normalized_alias, source)
        VALUES (rec.canonical_id, rec.old_name, lower(rec.old_name), 'dfis_identity_registry')
        ON CONFLICT (source, normalized_alias) DO UPDATE SET
            team_id = EXCLUDED.team_id,
            alias = EXCLUDED.alias;

        DELETE FROM public.teams WHERE team_id = rec.old_id;
    END LOOP;
END $$;

-- Full reviewed alias crosswalk for the legacy name-keyed rating and prior tables.
CREATE TEMP TABLE _dfis_team_name_aliases (
    alias text PRIMARY KEY,
    canonical_name text NOT NULL
) ON COMMIT DROP;

INSERT INTO _dfis_team_name_aliases(alias, canonical_name) VALUES
    ('Milan', 'AC Milan'),
    ('A.C. Milan', 'AC Milan'),
    ('Internazionale', 'Inter'),
    ('Inter Milan', 'Inter'),
    ('FC Internazionale', 'Inter'),
    ('Ath Bilbao', 'Athletic Club'),
    ('Athletic Bilbao', 'Athletic Club'),
    ('Atl. Madrid', 'Atlético Madrid'),
    ('Atletico Madrid', 'Atlético Madrid'),
    ('Ath Madrid', 'Atlético Madrid'),
    ('Atletico de Madrid', 'Atlético Madrid'),
    ('B. Monchengladbach', 'Borussia Mönchengladbach'),
    ('M''gladbach', 'Borussia Mönchengladbach'),
    ('Gladbach', 'Borussia Mönchengladbach'),
    ('Brighton', 'Brighton & Hove Albion'),
    ('FC Koln', 'FC Cologne'),
    ('1. FC Köln', 'FC Cologne'),
    ('Koln', 'FC Cologne'),
    ('Cologne', 'FC Cologne'),
    ('Hamburg SV', 'Hamburger SV'),
    ('Ipswich', 'Ipswich Town'),
    ('Leeds', 'Leeds United'),
    ('Luton', 'Luton Town'),
    ('Manchester Utd', 'Manchester United'),
    ('Man United', 'Manchester United'),
    ('Man Utd', 'Manchester United'),
    ('Man City', 'Manchester City'),
    ('Newcastle', 'Newcastle United'),
    ('Nottingham', 'Nottingham Forest'),
    ('Nott''m Forest', 'Nottingham Forest'),
    ('Nottm Forest', 'Nottingham Forest'),
    ('PSG', 'Paris Saint-Germain'),
    ('Paris SG', 'Paris Saint-Germain'),
    ('Paris Saint Germain', 'Paris Saint-Germain'),
    ('PAE AEK', 'AEK Athens'),
    ('Feyenoord', 'Feyenoord Rotterdam'),
    ('Viking', 'Viking FK'),
    ('Slavia Praha', 'Slavia Prague'),
    ('Paderborn', 'SC Paderborn 07'),
    ('Stuttgart', 'VfB Stuttgart'),
    ('Tottenham', 'Tottenham Hotspur'),
    ('Spurs', 'Tottenham Hotspur'),
    ('West Ham', 'West Ham United'),
    ('Wolves', 'Wolverhampton Wanderers'),
    ('Union Berlin', '1. FC Union Berlin'),
    ('Auxerre', 'AJ Auxerre'),
    ('Betis', 'Real Betis'),
    ('Dortmund', 'Borussia Dortmund'),
    ('Hoffenheim', 'TSG Hoffenheim'),
    ('Roma', 'AS Roma'),
    ('Rennes', 'Stade Rennais'),
    ('Monaco', 'AS Monaco'),
    ('Leverkusen', 'Bayer Leverkusen'),
    ('Augsburg', 'FC Augsburg'),
    ('Freiburg', 'SC Freiburg'),
    ('Ein Frankfurt', 'Eintracht Frankfurt'),
    ('Vallecano', 'Rayo Vallecano'),
    ('Sociedad', 'Real Sociedad');

-- Extend the reviewed crosswalk with every unambiguous provider alias already
-- registered in the database. Ambiguous aliases are deliberately excluded.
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
INSERT INTO _dfis_team_name_aliases(alias, canonical_name)
SELECT candidate.alias, candidate.canonical_name
FROM alias_candidates candidate
WHERE NOT EXISTS (
    SELECT 1 FROM _dfis_team_name_aliases reviewed
    WHERE lower(reviewed.alias) = candidate.alias_key
)
ON CONFLICT (alias) DO NOTHING;

-- Merge legacy learned ratings by sample-weighted means, preserving sample counts.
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
LEFT JOIN _dfis_team_name_aliases alias_map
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
USING _dfis_team_name_aliases alias_map
WHERE lower(rating.team_name) = lower(alias_map.alias)
  AND lower(rating.team_name) <> lower(alias_map.canonical_name);

-- The legacy Bayesian-prior table has no sample-count column. When multiple
-- spellings exist, combine them as an equal-weight mixture (including between-
-- mean variance) rather than pretending one row is newer or more reliable.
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
LEFT JOIN _dfis_team_name_aliases alias_map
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
USING _dfis_team_name_aliases alias_map
WHERE lower(prior.team_name) = lower(alias_map.alias)
  AND lower(prior.team_name) <> lower(alias_map.canonical_name);

-- Register all reviewed aliases against the surviving canonical team entities.
INSERT INTO public.team_aliases(team_id, alias, normalized_alias, source)
SELECT team.team_id, alias_map.alias, lower(alias_map.alias), 'dfis_identity_registry'
FROM _dfis_team_name_aliases alias_map
JOIN public.teams team
  ON lower(team.canonical_name) = lower(alias_map.canonical_name)
ON CONFLICT (source, normalized_alias) DO UPDATE SET
    team_id = EXCLUDED.team_id,
    alias = EXCLUDED.alias;
