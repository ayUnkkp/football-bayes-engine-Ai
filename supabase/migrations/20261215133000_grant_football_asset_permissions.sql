-- The DFIS backend uses the service_role key for server-side asset persistence.
-- Do not grant anon/authenticated access to asset metadata.
grant select, insert, update on table public.football_assets to service_role;
