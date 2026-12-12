-- DFIS safe learning-control split.
-- IMPORTANT: This migration preserves public.team_ratings and does not replay
-- matches_history rows. Do NOT run 20261212_fresh_start_residual_ml.sql:
-- that older migration deletes all team_ratings on first epoch creation.
--
-- rating_learning_started_at controls which newly finished matches may be
-- considered by bootstrap. Existing ratings remain the baseline.
-- ml_training_started_at independently controls the historical archive window.

CREATE TABLE IF NOT EXISTS public.dfis_learning_control (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    learning_started_at timestamptz NOT NULL,
    rating_learning_started_at timestamptz,
    ml_training_started_at timestamptz,
    epoch_name text NOT NULL DEFAULT 'DFIS-safe-split-v1',
    created_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE public.dfis_learning_control
    ADD COLUMN IF NOT EXISTS rating_learning_started_at timestamptz;

ALTER TABLE public.dfis_learning_control
    ADD COLUMN IF NOT EXISTS ml_training_started_at timestamptz;

DO $dfis$
DECLARE
    v_now timestamptz := now();
    v_ml_start timestamptz;
BEGIN
    SELECT MIN(match_date)
      INTO v_ml_start
      FROM public.match_feature_archive
     WHERE feature_data->>'ml_base_lambda_h' IS NOT NULL
       AND feature_data->>'ml_base_lambda_a' IS NOT NULL
       AND feature_data->>'goals_h' IS NOT NULL
       AND feature_data->>'goals_a' IS NOT NULL;

    IF NOT EXISTS (
        SELECT 1
          FROM public.dfis_learning_control
         WHERE singleton = true
    ) THEN
        INSERT INTO public.dfis_learning_control (
            singleton,
            learning_started_at,
            rating_learning_started_at,
            ml_training_started_at,
            epoch_name
        ) VALUES (
            true,
            v_now,
            v_now,
            COALESCE(v_ml_start, v_now),
            'DFIS-safe-split-v1'
        );
    ELSE
        -- Preserve an existing legacy start date if a control row already exists.
        UPDATE public.dfis_learning_control
           SET rating_learning_started_at =
                   COALESCE(rating_learning_started_at, learning_started_at, v_now),
               ml_training_started_at =
                   COALESCE(ml_training_started_at, v_ml_start, learning_started_at, v_now)
         WHERE singleton = true;
    END IF;
END;
$dfis$;

ALTER TABLE public.dfis_learning_control
    ALTER COLUMN rating_learning_started_at SET NOT NULL;

ALTER TABLE public.dfis_learning_control
    ALTER COLUMN ml_training_started_at SET NOT NULL;

GRANT SELECT ON TABLE public.dfis_learning_control TO service_role;

COMMENT ON TABLE public.dfis_learning_control IS
    'DFIS split controls: rating continuation and ML archive training use independent cutoffs. Existing team ratings are preserved.';
