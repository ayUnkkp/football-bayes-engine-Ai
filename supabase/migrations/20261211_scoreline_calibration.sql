-- Empirical negative-binomial overdispersion profiles from archived
-- pre-match lambdas and final scores. Uses pooled moment estimation rather
-- than averaging noisy per-match dispersion estimates.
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
  SELECT *
  FROM parsed
  WHERE lambda_h > 0 AND lambda_a > 0
    AND goals_h >= 0 AND goals_a >= 0
),
league_stats AS (
  SELECT league_key, COUNT(*)::integer AS sample_count,
    SUM((goals_h-lambda_h)*(goals_h-lambda_h)-lambda_h) AS num_h,
    SUM(lambda_h*lambda_h) AS den_h,
    SUM((goals_a-lambda_a)*(goals_a-lambda_a)-lambda_a) AS num_a,
    SUM(lambda_a*lambda_a) AS den_a
  FROM valid GROUP BY league_key
),
all_stats AS (
  SELECT '__GLOBAL__'::text AS league_key, COUNT(*)::integer AS sample_count,
    SUM((goals_h-lambda_h)*(goals_h-lambda_h)-lambda_h) AS num_h,
    SUM(lambda_h*lambda_h) AS den_h,
    SUM((goals_a-lambda_a)*(goals_a-lambda_a)-lambda_a) AS num_a,
    SUM(lambda_a*lambda_a) AS den_a
  FROM valid
),
combined AS (
  SELECT * FROM league_stats
  UNION ALL
  SELECT * FROM all_stats
)
SELECT league_key, sample_count,
  GREATEST(0.03, LEAST(0.95, COALESCE(num_h / NULLIF(den_h,0),0)))::numeric(8,5) AS phi_home,
  GREATEST(0.03, LEAST(0.95, COALESCE(num_a / NULLIF(den_a,0),0)))::numeric(8,5) AS phi_away
FROM combined;

GRANT SELECT ON TABLE public.scoreline_calibration_profiles TO service_role;
