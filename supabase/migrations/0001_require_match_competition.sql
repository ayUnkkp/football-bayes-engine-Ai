-- DFIS migration 0001
-- Every canonical match must belong to a competition.
-- Fail safely instead of silently discarding or rewriting any existing row.

DO $$
BEGIN
    IF EXISTS (
        SELECT 1
        FROM public.matches
        WHERE competition_id IS NULL
    ) THEN
        RAISE EXCEPTION
            'Cannot enforce matches.competition_id NOT NULL: NULL rows exist. '
            'Resolve them explicitly before applying this migration.';
    END IF;
END
$$;

ALTER TABLE public.matches
    ALTER COLUMN competition_id SET NOT NULL;
