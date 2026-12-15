-- Persisted football crests for DFIS UI. Does not touch prediction or learning tables.
create table if not exists public.football_assets (
  asset_key text primary key,
  asset_type text not null check (asset_type in ('team', 'competition')),
  source_provider text not null default 'espn',
  source_url text not null,
  storage_path text not null,
  public_url text not null,
  updated_at timestamptz not null default now()
);

alter table public.football_assets enable row level security;

insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values (
  'dfis-football-assets',
  'dfis-football-assets',
  true,
  2097152,
  array['image/png', 'image/jpeg', 'image/webp']
)
on conflict (id) do update
set public = excluded.public,
    file_size_limit = excluded.file_size_limit,
    allowed_mime_types = excluded.allowed_mime_types;

alter table public.matches_history
  add column if not exists home_logo_url text,
  add column if not exists away_logo_url text,
  add column if not exists league_logo_url text;
