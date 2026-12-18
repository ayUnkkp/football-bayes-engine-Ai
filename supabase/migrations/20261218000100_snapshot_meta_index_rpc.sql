CREATE OR REPLACE FUNCTION public.dfis_latest_snapshot_meta_index(p_match_ids text[])
RETURNS TABLE (
    match_id text,
    created_at timestamptz,
    stage_label text,
    minute integer,
    prob_home double precision,
    prob_draw double precision,
    prob_away double precision,
    top_scores_meta jsonb
)
LANGUAGE sql
STABLE
SECURITY INVOKER
SET search_path = public
AS $function$
    SELECT DISTINCT ON (ps.match_id)
        ps.match_id,
        ps.created_at,
        ps.stage_label,
        ps.minute,
        ps.prob_home,
        ps.prob_draw,
        ps.prob_away,
        ps.top_scores -> '_dfis_meta' AS top_scores_meta
    FROM public.prediction_snapshots AS ps
    WHERE ps.match_id = ANY(COALESCE(p_match_ids, ARRAY[]::text[]))
    ORDER BY ps.match_id, ps.created_at DESC, ps.id DESC;
$function$;

REVOKE ALL ON FUNCTION public.dfis_latest_snapshot_meta_index(text[]) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.dfis_latest_snapshot_meta_index(text[]) TO anon, authenticated, service_role;
NOTIFY pgrst, 'reload schema';
