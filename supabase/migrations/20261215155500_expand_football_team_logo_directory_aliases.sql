CREATE OR REPLACE VIEW public.football_team_logo_directory AS
WITH single_espn_ids AS (
    SELECT team_id, MIN(provider_team_id::bigint) AS provider_team_id
    FROM public.provider_team_identities
    WHERE provider = 'espn' AND provider_team_id ~ '^[0-9]+$'
    GROUP BY team_id
    HAVING COUNT(DISTINCT provider_team_id) = 1
),
eligible_team_logos AS (
    SELECT
        t.team_id,
        COALESCE(
            fa.public_url,
            CASE WHEN p.provider_team_id IS NOT NULL
                THEN 'https://a.espncdn.com/i/teamlogos/soccer/500/' || p.provider_team_id::text || '.png'
                ELSE NULL
            END
        ) AS logo_url
    FROM public.teams t
    LEFT JOIN single_espn_ids p ON p.team_id = t.team_id
    LEFT JOIN public.football_assets fa ON fa.asset_key = 'team:' || t.team_id::text
    WHERE fa.public_url IS NOT NULL OR p.provider_team_id IS NOT NULL
),
raw_aliases AS (
    SELECT a.team_id, a.alias AS alias_name
    FROM public.team_aliases a
    WHERE a.alias IS NOT NULL AND btrim(a.alias) <> ''
    UNION
    SELECT p.team_id, p.observed_name AS alias_name
    FROM public.provider_team_identities p
    WHERE p.provider = 'espn' AND p.observed_name IS NOT NULL AND btrim(p.observed_name) <> ''
    UNION
    SELECT t.team_id, t.canonical_name AS alias_name
    FROM public.teams t
    WHERE t.canonical_name IS NOT NULL AND btrim(t.canonical_name) <> ''
)
SELECT
    lower(regexp_replace(r.alias_name, '[^a-zA-Z0-9]+', ' ', 'g')) AS normalized_alias,
    t.canonical_name,
    e.logo_url,
    r.team_id,
    r.alias_name
FROM raw_aliases r
JOIN public.teams t ON t.team_id = r.team_id
LEFT JOIN eligible_team_logos e ON e.team_id = r.team_id;

GRANT SELECT ON public.football_team_logo_directory TO anon, authenticated;
