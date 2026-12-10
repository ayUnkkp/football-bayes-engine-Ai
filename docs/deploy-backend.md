# Deploy the central DFIS backend

The frontend is static and can remain on GitHub Pages. Deploy this FastAPI service separately as one public web service.

## Container

The repository includes a Dockerfile. Configure the hosting service to build from the repository root and expose the container's HTTP port. The process binds to `0.0.0.0` and uses the platform-provided `PORT` value.

## Required backend secrets

Set these as private environment variables in the backend hosting dashboard:

- `SUPABASE_URL`
- `SUPABASE_SERVICE_ROLE_KEY`
- `GEMINI_API_KEY` (optional; enables cached AI commentary for matches with a saved DFIS prediction)

Set `API_FOOTBALL_KEY` on both ingestion jobs; the public Web Service does not need it. Never put any of these values in GitHub Pages settings, browser JavaScript, or public build artifacts.

Recommended non-secret settings:

- `DFIS_ENVIRONMENT=production`
- `DFIS_CORS_ORIGINS=https://ayunkkp.github.io` (replace with the exact deployed frontend origin)
- `DFIS_API_DAILY_REQUEST_BUDGET=100`
- `DFIS_API_BUDGET_DB_PATH=/data/dfis_request_budget.sqlite3`
- `DFIS_GEMINI_MODEL=gemini-3.8-flash` (optional; choose a model enabled for your Gemini API project)
- `DFIS_API_FOOTBALL_LEAGUES=39,140,135` (Premier League, La Liga, Serie A)
- `DFIS_API_FOOTBALL_LIVE_POLL_MINUTES=30`
- `DFIS_ESPN_SOCCER_LEAGUES=ger.1=Bundesliga,fra.1=Ligue 1,uefa.champions=UEFA Champions League`
- `DFIS_SYNC_LOOKAHEAD_DAYS=150`

## Persistent quota ledger

The API-Football budget ledger is SQLite-backed. The Cron jobs below have a fixed upper bound: three API-Football schedule calls per daily run and at most one live call per live run; live polling also skips when no match is near kickoff. Cron runs do not share a disk, so keep these configured schedules bounded and account for any other service using the same API-Football key.

## Automatic multi-source fixture updates

The default competition assignment is split to avoid duplicate fixture feeds: API-Football supplies Premier League, La Liga and Serie A; ESPN supplies Bundesliga, Ligue 1 and UEFA Champions League. API-Football uses its authenticated v3 fixtures endpoint. ESPN uses its public, undocumented soccer scoreboard endpoint, so its availability or response format can change without notice.

Create two separate **Cron Jobs** in Render, both connected to this repository and branch `dfis-rebuild`, using the Dockerfile at the repository root. Add the Supabase variables, `API_FOOTBALL_KEY`, and source settings above to each job. Do not reuse or alter the Render service used by `main`.

1. **Schedule sync:** command `python -m app.jobs.sync_fixtures schedule`; schedule `15 2 * * *` (daily at 02:15 UTC). This fetches the rolling API-Football window and ESPN month scoreboards through the configured lookahead.
2. **Live sync:** command `python -m app.jobs.sync_fixtures live`; schedule `*/15 * * * *`. It checks Supabase first and skips provider calls when no configured competition has a fixture in the recent/near-kickoff window. API-Football live calls default to every 30 minutes. ESPN's undocumented scoreboard is polled hourly to reduce load.

For Docker-based Cron Jobs, set each command in **Advanced → Docker Command**. Render Cron schedules use UTC, can read environment variables, and do not have persistent disks. The Runs page shows the output of each scheduled sync. Check the current plan in Render before creating both jobs.

## Database setup

The migrations in this repository assume the canonical `public.competitions`, `public.teams`, and `public.matches` tables already exist. They do not create or import the legacy/core schema.

1. Confirm the canonical tables and the columns used by the backend are present in the existing Supabase project.
2. Before applying migration `0001_require_match_competition.sql`, check for matches without a competition:

   ```sql
   select count(*) from public.matches where competition_id is null;
   ```

   Resolve any such rows explicitly before continuing. Migration 0001 deliberately fails when unresolved rows exist.
3. Apply migrations `0001_require_match_competition.sql` through `0005_provider_ingestion_support.sql` in numeric order, using the Supabase SQL editor or the project's migration workflow.

Migration 0002 creates the DFIS-owned prediction and team-strength read models and permits public SELECT only. Migration 0003 adds backend-managed provider competition mappings. Migration 0005 adds provider team aliases and match provenance tables. Writes remain backend-only through the service-role credential.

The prediction and strength tables are empty until a server-side model pipeline writes snapshots. The fixture API serves canonical rows, and the schedule/live Cron jobs populate and refresh them. Gemini commentary is generated on first request for a stored prediction, then cached against that prediction snapshot. It uses only stored DFIS probabilities, expected goals and available team-strength values; it does not fetch team news and never changes the numerical prediction. Requests consume Gemini API quota, so add the key only after setting usage limits in Google AI Studio. The key stays in Render's backend environment variables.

## Smoke checks

After deployment:

- `GET /health` should return `{"status":"ok",...}`.
- `GET /api/fixtures` should return a JSON object with `items` and `count`.
- Prediction, team-strength and AI-insight routes need persisted model rows; the AI route also needs `GEMINI_API_KEY`.
- After creating the Cron Jobs, check their **Runs** pages for imported/skipped counts and verify fixtures appear through `/api/fixtures`.

Do not deploy the backend with the frontend's static hosting. The frontend calls this backend's public URL; visitors do not need accounts or API keys.
