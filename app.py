DO $$
DECLARE
  t text;
BEGIN
  FOREACH t IN ARRAY ARRAY[
    'teams',
    'team_aliases',
    'competitions',
    'competition_sources',
    'matches',
    'match_sources',
    'dfis_match_enrichments',
    'dfis_team_match_facts',
    'dfis_match_collection_state',
    'dfis_history_sync_cursors'
  ] LOOP
    IF to_regclass(format('public.%I', t)) IS NOT NULL THEN
      EXECUTE format(
        'GRANT SELECT, INSERT, UPDATE ON TABLE public.%I TO service_role',
        t
      );
    END IF;
  END LOOP;
END $$;
