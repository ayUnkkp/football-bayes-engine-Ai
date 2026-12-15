INSERT INTO public.provider_team_identities
    (provider, namespace, provider_team_id, team_id, observed_name, identity_method)
SELECT 'espn', 'eng.1', '306', t.team_id, 'Hull City', 'provider_id_confirmed'
FROM public.teams t
WHERE t.canonical_name = 'Hull City'
UNION ALL
SELECT 'espn', 'eng.1', '367', t.team_id, 'Tottenham Hotspur', 'provider_id_confirmed'
FROM public.teams t
WHERE t.canonical_name = 'Tottenham Hotspur'
ON CONFLICT (provider, namespace, provider_team_id) DO NOTHING;
