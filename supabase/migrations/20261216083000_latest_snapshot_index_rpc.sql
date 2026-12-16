CREATE OR REPLACE FUNCTION public.dfis_latest_snapshot_index(p_match_ids text[])
RETURNS TABLE (
    match_id text,
    created_at timestamptz,
    prob_home double precision,
    prob_draw double precision,
    prob_away double precision,
    minute integer,
    stage_label text
)
LANGUAGE sql
STABLE
SECURITY INVOKER
SET search_path = public
AS $function$
    SELECT DISTINCT ON (ps.match_id)
        ps.match_id,
        ps.created_at,
        ps.prob_home,
        ps.prob_draw,
        ps.prob_away,
        ps.minute,
        ps.stage_label
    FROM public.prediction_snapshots AS ps
    WHERE ps.match_id = ANY(COALESCE(p_match_ids, ARRAY[]::text[]))
    ORDER BY ps.match_id, ps.created_at DESC, ps.id DESC;
$function$;

REVOKE ALL ON FUNCTION public.dfis_latest_snapshot_index(text[]) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.dfis_latest_snapshot_index(text[]) TO anon, authenticated, service_role;
NOTIFY pgrst, 'reload schema';
