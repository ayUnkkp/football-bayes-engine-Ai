-- Supplemental provider fields belong to an ESPN-established canonical match.
create table if not exists public.dfis_match_enrichments (
    enrichment_id bigint generated always as identity primary key,
    match_id uuid not null references public.matches(match_id) on delete cascade,
    provider text not null,
    provider_match_id text not null,
    data jsonb not null default '{}'::jsonb,
    field_provenance jsonb not null default '{}'::jsonb,
    collected_at timestamptz not null default now(),
    constraint dfis_match_enrichments_match_provider_unique unique (match_id, provider),
    constraint dfis_match_enrichments_provider_id_unique unique (provider, provider_match_id)
);

create index if not exists dfis_match_enrichments_match_idx
    on public.dfis_match_enrichments (match_id);

alter table public.dfis_match_enrichments enable row level security;
-- No public policies. Only the trusted backend service role may write/read provider details.
