ALTER TABLE public.matches_history
  ADD COLUMN IF NOT EXISTS round_label text;

COMMENT ON COLUMN public.matches_history.round_label IS
  'Normalized competition stage/round label from the ESPN event feed; NULL when the provider does not expose a reliable round.';
