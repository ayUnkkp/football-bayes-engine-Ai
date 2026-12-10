-- Cached AI commentary is tied to one immutable DFIS prediction snapshot.
-- Only the trusted backend service role writes; public clients can read ready output.
create table if not exists public.dfis_match_insights (
    id bigint generated always as identity primary key,
    prediction_snapshot_id bigint not null unique
        references public.dfis_prediction_snapshots(id) on delete cascade,
    status text not null check (status in ('pending', 'ready', 'failed')),
    insight text,
    model text not null,
    created_at timestamptz not null default now(),
    constraint ready_insight_must_have_text check (status <> 'ready' or insight is not null)
);

alter table public.dfis_match_insights enable row level security;
drop policy if exists "public can read DFIS match insights" on public.dfis_match_insights;
create policy "public can read DFIS match insights"
    on public.dfis_match_insights for select to anon, authenticated using (status = 'ready');

-- No public insert, update, or delete policies are created. Writes use the backend
-- service role, which must stay in Render and must never be exposed to the website.
