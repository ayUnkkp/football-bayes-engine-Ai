-- Read-path indexes only. These do not alter prediction, learning, or retention behavior.
CREATE INDEX IF NOT EXISTS prediction_snapshots_created_at_desc_idx
  ON public.prediction_snapshots (created_at DESC);

CREATE INDEX IF NOT EXISTS prediction_snapshots_match_id_created_at_idx
  ON public.prediction_snapshots (match_id, created_at ASC);
