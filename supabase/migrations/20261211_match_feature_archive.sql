-- DFIS persistent match feature archive and database-side team aggregates.
-- Run once in Supabase SQL Editor before deploying the matching app.py.

CREATE TABLE IF NOT EXISTS public.match_feature_archive (
  match_id text PRIMARY KEY,
  match_date timestamptz,
  league text,
  home_team text NOT NULL,
  away_team text NOT NULL,
  feature_data jsonb NOT NULL DEFAULT '{}'::jsonb,
  source text NOT NULL DEFAULT 'DFIS_final_snapshot',
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_match_feature_archive_date
  ON public.match_feature_archive (match_date DESC);
CREATE INDEX IF NOT EXISTS idx_match_feature_archive_home
  ON public.match_feature_archive (home_team);
CREATE INDEX IF NOT EXISTS idx_match_feature_archive_away
  ON public.match_feature_archive (away_team);

CREATE OR REPLACE VIEW public.team_feature_profiles AS
WITH team_rows AS (
  SELECT
    home_team AS team_name,
    feature_data->>'shots_h' AS shots,
    feature_data->>'sot_h' AS sot,
    feature_data->>'shot_accuracy_h' AS shot_accuracy,
    feature_data->>'goals_h' AS goals,
    feature_data->>'goals_a' AS conceded,
    feature_data->>'possession_h' AS possession,
    feature_data->>'corners_h' AS corners
  FROM public.match_feature_archive
  UNION ALL
  SELECT
    away_team AS team_name,
    feature_data->>'shots_a' AS shots,
    feature_data->>'sot_a' AS sot,
    feature_data->>'shot_accuracy_a' AS shot_accuracy,
    feature_data->>'goals_a' AS goals,
    feature_data->>'goals_h' AS conceded,
    feature_data->>'possession_a' AS possession,
    feature_data->>'corners_a' AS corners
  FROM public.match_feature_archive
)
SELECT
  team_name,
  COUNT(*)::integer AS matches_count,
  COUNT(shot_accuracy)::integer AS accuracy_count,
  AVG(shots::numeric) AS avg_shots,
  AVG(sot::numeric) AS avg_sot,
  AVG(shot_accuracy::numeric) AS avg_shot_accuracy,
  AVG(goals::numeric) AS avg_goals,
  AVG(conceded::numeric) AS avg_conceded,
  AVG(possession::numeric) AS avg_possession,
  AVG(corners::numeric) AS avg_corners
FROM team_rows
GROUP BY team_name;

-- The backend uses the Supabase service role through PostgREST.
GRANT ALL ON TABLE public.match_feature_archive TO service_role;
GRANT SELECT ON TABLE public.team_feature_profiles TO service_role;
