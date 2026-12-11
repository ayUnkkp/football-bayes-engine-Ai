-- Empirical scoreline dispersion profiles derived only from archived pre-match
-- lambdas and final scores. The view refreshes automatically as archives grow.
-- Apply after 20261211_match_feature_archive.sql.

CREATE OR REPLACE VIEW public.scoreline_calibration_profiles AS
WITH parsed AS (
  SELECT
    COALESCE(NULLIF(league, ''), 'UNKNOWN') AS league_key,
    NULLIF(feature_data->>'prematch_lambda_h', '')::numeric AS lambda_h,
    NULLIF(feature_data->>'prematch_lambda_a', '')::numeric AS lambda_a,
    NULLIF(feature_data->>'goals_h', '')::numeric AS goals_h,
    NULLIF(feature_data->>'goals_a', '')::numeric AS goals_a
  FROM public.match_feature_archive
),
valid AS (
  SELECT
    league_key,
    lambda_h,
    lambda_a,
    goals_h,
    goals_a,
    GREATEST(0.03, LEAST(0.95,
      ((goals_h - lambda_h) * (goals_h - lambda_h) - lambda_h)
      / NULLIF(lambda_h * lambda_h, 0)
    )) AS phi_h,
    GREATEST(0.03, LEAST(0.95,
      ((goals_a - lambda_a) * (goals_a - lambda_a) - lambda_a)
      / NULLIF(lambda_a * lambda_a, 0)
    )) AS phi_a
  FROM parsed
  WHERE lambda_h > 0 AND lambda_a > 0
    AND goals_h >= 0 AND goals_a >= 0
),
grouped AS (
  SELECT league_key, COUNT(*)::integer AS sample_count,
         AVG(phi_h)::numeric AS phi_home,
         AVG(phi_a)::numeric AS phi_away
  FROM valid
  GROUP BY league_key
  UNION ALL
  SELECT '__GLOBAL__', COUNT(*)::integer,
         AVG(phi_h)::numeric, AVG(phi_a)::numeric
  FROM valid
)
SELECT league_key, sample_count,
       ROUND(phi_home, 5) AS phi_home,
       ROUND(phi_away, 5) AS phi_away
FROM grouped;

GRANT SELECT ON TABLE public.scoreline_calibration_profiles TO service_role;
