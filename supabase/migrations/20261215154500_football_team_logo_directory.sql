CREATE OR REPLACE VIEW public.football_team_logo_directory AS
WITH unique_aliases AS (
    SELECT normalized_alias, MIN(team_id::text)::uuid AS team_id
    FROM public.team_aliases
    WHERE normalized_alias IS NOT NULL AND normalized_alias <> ''
    GROUP BY normalized_alias
    HAVING COUNT(DISTINCT team_id) = 1
),
single_espn_ids AS (
    SELECT team_id, MIN(provider_team_id::bigint) AS provider_team_id
    FROM public.provider_team_identities
    WHERE provider = 'espn' AND provider_team_id ~ '^[0-9]+$'
    GROUP BY team_id
    HAVING COUNT(DISTINCT provider_team_id) = 1
)
SELECT
    ua.normalized_alias,
    t.canonical_name,
    COALESCE(
        fa.public_url,
        CASE WHEN p.provider_team_id IS NOT NULL
            THEN 'https://a.espncdn.com/i/teamlogos/soccer/500/' || p.provider_team_id::text || '.png'
            ELSE NULL
        END
    ) AS logo_url
FROM unique_aliases ua
JOIN public.teams t ON t.team_id = ua.team_id
LEFT JOIN single_espn_ids p ON p.team_id = ua.team_id
LEFT JOIN public.football_assets fa ON fa.asset_key = 'team:' || ua.team_id::text
WHERE fa.public_url IS NOT NULL OR p.provider_team_id IS NOT NULL;

GRANT SELECT ON public.football_team_logo_directory TO anon, authenticated;
