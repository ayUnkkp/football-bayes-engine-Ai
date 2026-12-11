-- DFIS live match clock anchor fields
-- Run once in Supabase SQL Editor before deploying the updated app.py.
ALTER TABLE public.matches_history
  ADD COLUMN IF NOT EXISTS clock_minute integer,
  ADD COLUMN IF NOT EXISTS clock_label text,
  ADD COLUMN IF NOT EXISTS clock_seconds integer,
  ADD COLUMN IF NOT EXISTS clock_observed_at timestamptz;
