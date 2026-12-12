-- DFIS atomic, idempotent post-match rating commit.
-- Run once in Supabase SQL Editor before deploying the matching app.py.
-- Ratings and matches_history.is_learned are committed or rolled back together.

CREATE TABLE IF NOT EXISTS public.match_learning_ledger (
  match_id text PRIMARY KEY,
  home_team text NOT NULL,
  away_team text NOT NULL,
  expected_home_matches integer NOT NULL,
  expected_away_matches integer NOT NULL,
  home_rating_after jsonb NOT NULL,
  away_rating_after jsonb NOT NULL,
  algorithm_version text NOT NULL DEFAULT 'DFIS-rating-v1',
  learned_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_match_learning_ledger_learned_at
  ON public.match_learning_ledger (learned_at DESC);

GRANT SELECT, INSERT ON TABLE public.match_learning_ledger TO service_role;

CREATE OR REPLACE FUNCTION public.dfis_commit_match_learning(
  p_match_id text,
  p_home_rating jsonb,
  p_away_rating jsonb,
  p_expected_home_matches integer,
  p_expected_away_matches integer
)
RETURNS jsonb
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = public
AS $$
DECLARE
  v_is_learned boolean;
  v_home_team text;
  v_away_team text;
  v_home_count integer;
  v_away_count integer;
BEGIN
  SELECT COALESCE(is_learned, false)
    INTO v_is_learned
    FROM public.matches_history
   WHERE match_id = p_match_id
   FOR UPDATE;

  IF NOT FOUND THEN
    RETURN jsonb_build_object('status', 'match_not_found');
  END IF;

  IF v_is_learned THEN
    RETURN jsonb_build_object('status', 'already_learned');
  END IF;

  v_home_team := NULLIF(p_home_rating->>'team_name', '');
  v_away_team := NULLIF(p_away_rating->>'team_name', '');

  IF v_home_team IS NULL OR v_away_team IS NULL OR v_home_team = v_away_team THEN
    RAISE EXCEPTION 'Invalid home/away team names for match %', p_match_id;
  END IF;

  -- Advisory locks also cover teams without a team_ratings row yet.
  -- Acquire both in deterministic order to avoid lock-order deadlocks.
  IF v_home_team < v_away_team THEN
    PERFORM pg_advisory_xact_lock(hashtextextended(v_home_team, 0));
    PERFORM pg_advisory_xact_lock(hashtextextended(v_away_team, 0));
  ELSE
    PERFORM pg_advisory_xact_lock(hashtextextended(v_away_team, 0));
    PERFORM pg_advisory_xact_lock(hashtextextended(v_home_team, 0));
  END IF;

  SELECT COALESCE((SELECT matches_learned FROM public.team_ratings WHERE team_name = v_home_team), 0)
    INTO v_home_count;
  SELECT COALESCE((SELECT matches_learned FROM public.team_ratings WHERE team_name = v_away_team), 0)
    INTO v_away_count;

  IF v_home_count <> COALESCE(p_expected_home_matches, 0)
     OR v_away_count <> COALESCE(p_expected_away_matches, 0) THEN
    RETURN jsonb_build_object(
      'status', 'stale_rating_state',
      'home_matches_now', v_home_count,
      'away_matches_now', v_away_count
    );
  END IF;

  INSERT INTO public.team_ratings
    (team_name, league, attack_strength, defense_weakness, matches_learned, updated_at)
  VALUES
    (v_home_team,
     COALESCE(p_home_rating->>'league', ''),
     (p_home_rating->>'attack_strength')::double precision,
     (p_home_rating->>'defense_weakness')::double precision,
     (p_home_rating->>'matches_learned')::integer,
     COALESCE((p_home_rating->>'updated_at')::timestamptz, now())),
    (v_away_team,
     COALESCE(p_away_rating->>'league', ''),
     (p_away_rating->>'attack_strength')::double precision,
     (p_away_rating->>'defense_weakness')::double precision,
     (p_away_rating->>'matches_learned')::integer,
     COALESCE((p_away_rating->>'updated_at')::timestamptz, now()))
  ON CONFLICT (team_name) DO UPDATE SET
    league = EXCLUDED.league,
    attack_strength = EXCLUDED.attack_strength,
    defense_weakness = EXCLUDED.defense_weakness,
    matches_learned = EXCLUDED.matches_learned,
    updated_at = EXCLUDED.updated_at;

  INSERT INTO public.match_learning_ledger (
    match_id, home_team, away_team,
    expected_home_matches, expected_away_matches,
    home_rating_after, away_rating_after, algorithm_version
  ) VALUES (
    p_match_id, v_home_team, v_away_team,
    COALESCE(p_expected_home_matches, 0), COALESCE(p_expected_away_matches, 0),
    p_home_rating, p_away_rating, 'DFIS-rating-v1'
  );

  UPDATE public.matches_history
     SET is_learned = true
   WHERE match_id = p_match_id;

  RETURN jsonb_build_object('status', 'learned');
END;
$$;

REVOKE ALL ON FUNCTION public.dfis_commit_match_learning(text, jsonb, jsonb, integer, integer) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.dfis_commit_match_learning(text, jsonb, jsonb, integer, integer) TO service_role;
