-- DFIS fresh-start epoch and isolated residual ML.
-- Run once in Supabase SQL Editor before deploying the matching app.py.
-- This intentionally resets dynamic team ratings: all teams restart at neutral.
-- Existing match/archive rows are retained for audit but are excluded by epoch.

CREATE TABLE IF NOT EXISTS public.dfis_learning_control (
  singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
  learning_started_at timestamptz NOT NULL,
  epoch_name text NOT NULL DEFAULT 'DFIS-fresh-start-v1',
  created_at timestamptz NOT NULL DEFAULT now()
);

INSERT INTO public.dfis_learning_control (singleton, learning_started_at, epoch_name)
VALUES (true, now(), 'DFIS-fresh-start-v1')
ON CONFLICT (singleton) DO NOTHING;

-- Reset only learned team state. Historical match records remain untouched.
DELETE FROM public.team_ratings;

GRANT SELECT ON TABLE public.dfis_learning_control TO service_role;

COMMENT ON TABLE public.dfis_learning_control IS
  'DFIS active learning epoch. Match history before learning_started_at is not used for ratings, form, or ML training.';
