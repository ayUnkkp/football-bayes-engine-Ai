# Deploy the central DFIS backend

The frontend is static and can remain on GitHub Pages. Deploy this FastAPI service separately as one public web service.

## Container

The repository includes a Dockerfile. Configure the hosting service to build from the repository root and expose the container's HTTP port. The process binds to `0.0.0.0` and uses the platform-provided `PORT` value.

## Required backend secrets

Set these as private environment variables in the backend hosting dashboard:

- `SUPABASE_URL`
- `SUPABASE_SERVICE_ROLE_KEY`
- `GEMINI_API_KEY` (optional; enables cached AI commentary for matches with a saved DFIS prediction)

Set `FOOTBALL_DATA_KEY` on every service that runs fixture ingestion. This is the free fixtures/results fallback used when ESPN's scoreboard request fails. Set `API_FOOTBALL_KEY` only if you separately choose to enable API-Football enrichment/fallback. If cron-job.org calls the Web Service's protected sync endpoint, the keys must be configured on that Web Service. Never put any of these values in GitHub Pages settings, browser JavaScript, or public build artifacts.

Recommended non-secret settings:

- `DFIS_ENVIRONMENT=production`
- `DFIS_CORS_ORIGINS=https://ayunkkp.github.io` (replace with the exact deployed frontend origin)
- `DFIS_API_DAILY_REQUEST_BUDGET=100`
- `DFIS_API_BUDGET_DB_PATH=/data/dfis_request_budget.sqlite3`
- `DFIS_GEMINI_MODEL=gemini-3.8-flash` (optional; choose a model enabled for your Gemini API project)
- `DFIS_ENABLE_API_FOOTBALL_SYNC=true` (allows API-Football to fill an ESPN request failure for the same configured competitions, and to supplement fields missing from ESPN)
- `FOOTBALL_DATA_KEY=<your free football-data.org token>` (ESPN schedule fallback; covers the five top leagues and Champions League)
- `DFIS_FOOTBALL_DATA_TIMEOUT_SECONDS=20`
- `DFIS_API_FOOTBALL_LEAGUES=39,140,135,78,61,2` (used to find matching provider fixture IDs)
- `DFIS_API_FOOTBALL_ENRICHMENT_FIXTURE_LIMIT=8` (maximum matched live/finished fixtures checked in one schedule run)
- `DFIS_ESPN_SOCCER_LEAGUES=eng.1=Premier League,esp.1=La Liga,ita.1=Serie A,ger.1=Bundesliga,fra.1=Ligue 1,uefa.champions=UEFA Champions League`
- `DFIS_HISTORY_START_DATE=2023-07-01`
- `DFIS_HISTORY_MONTHS_PER_RUN=2`
- `DFIS_HISTORY_DETAILS_PER_RUN=40`
- `DFIS_SYNC_LOOKAHEAD_DAYS=150`

## Persistent quota ledger

The API-Football budget ledger is SQLite-backed. The schedule job makes one fixture lookup per configured competition and at most two detail calls for each of the bounded matches that need missing data. The live job uses ESPN only. Cron runs do not share a disk, so keep these configured schedules bounded and account for any other service using the same API-Football key.

## ESPN fixtures with field-level API-Football enrichment

ESPN remains the primary schedule source. If an ESPN scoreboard request fails, the backend requests that same configured competition and date window from football-data.org, retaining `football_data` provenance and the canonical competition name. The free account supports fixtures/results for the five top leagues and Champions League, but not every domestic cup; unmapped competitions remain unsynced by this fallback. The football-data.org token is server-only and is configured as `FOOTBALL_DATA_KEY`. API-Football remains an optional later fallback/enrichment source and requires `API_FOOTBALL_KEY` plus `DFIS_ENABLE_API_FOOTBALL_SYNC=true`. ESPN uses a public, undocumented scoreboard/summary endpoint, so its availability or response format can change without notice.

Create two separate **Cron Jobs** in Render, both connected to this repository and branch `dfis-rebuild`, using the Dockerfile at the repository root. Add Supabase variables and source settings to each job. Add the private `API_FOOTBALL_KEY` only to the schedule job. Do not reuse or alter the Render service used by `main`.

1. **Schedule + history sync:** command `python -m app.jobs.sync_fixtures schedule`; schedule `15 2 * * *` (daily at 02:15 UTC). This refreshes ESPN's rolling calendar, selectively fills missing fields, backfills two calendar months per competition from `DFIS_HISTORY_START_DATE`, and collects up to 40 completed match summaries into the training dataset. No separate history Cron Job is needed.
2. **Live sync:** command `python -m app.jobs.sync_fixtures live`; schedule `*/15 * * * *`. It checks Supabase first and polls ESPN's undocumented scoreboard hourly when a configured competition has a fixture near kickoff.

For Docker-based Cron Jobs, set each command in **Advanced → Docker Command**. Render Cron schedules use UTC, can read environment variables, and do not have persistent disks. The Runs page shows the output of each scheduled sync. Check the current plan in Render before creating the jobs.

## Free external scheduler (cron-job.org)

The same schedule can be triggered over HTTP without creating a Render Cron Job:

1. Add `DFIS_CRON_TRIGGER_SECRET` as a private environment variable on the Render **Web Service**. Use a long random value and deploy the service.
2. In cron-job.org, create a job for `https://<your-render-service>.onrender.com/api/internal/cron/sync-fixtures`.
3. Set method to `POST`, add header `Authorization` with value `Bearer <the-same-secret>`, and schedule it daily at `02:15 UTC` (`15 2 * * *`). No request body is needed.
4. Trigger once manually and verify the Render Web Service logs contain `DFIS fixture sync finished mode=schedule` and `History batch complete`.

The endpoint returns `202 Accepted`, rejects requests without the matching secret, and rejects a second run while one is already in progress. Keep the token only in Render's private environment and cron-job.org's private request-header settings.

## Database setup

The migrations in this repository assume the canonical `public.competitions`, `public.teams`, and `public.matches` tables already exist. They do not create or import the legacy/core schema.

1. Confirm the canonical tables and the columns used by the backend are present in the existing Supabase project.
2. Before applying migration `0001_require_match_competition.sql`, check for matches without a competition:

   ```sql
   select count(*) from public.matches where competition_id is null;
   ```

   Resolve any such rows explicitly before continuing. Migration 0001 deliberately fails when unresolved rows exist.
3. Apply migrations `0001_require_match_competition.sql` through `0008_incremental_team_learning.sql` in numeric order, using the Supabase SQL editor or the project's migration workflow.

Migration 0002 creates the DFIS-owned prediction and team-strength read models and permits public SELECT only. Migration 0003 adds backend-managed provider competition mappings. Migration 0005 adds provider team aliases and match provenance tables. Migration 0006 stores ESPN-first match details and API-Football-only missing fields. Migration 0007 creates the normalized team-by-match facts and incremental history cursors used as the model's training base. Writes remain backend-only through the service-role credential.

The prediction and strength tables are empty until a server-side model pipeline writes snapshots. The fixture API serves canonical rows, and the schedule/live Cron jobs populate and refresh them. Gemini commentary is generated on first request for a stored prediction, then cached against that prediction snapshot. It uses only stored DFIS probabilities, expected goals and available team-strength values; it does not fetch team news and never changes the numerical prediction. Requests consume Gemini API quota, so add the key only after setting usage limits in Google AI Studio. The key stays in Render's backend environment variables.

## Smoke checks

After deployment:

- `GET /health` should return `{"status":"ok",...}`.
- `GET /api/fixtures` should return a JSON object with `items` and `count`.
- Prediction, team-strength and AI-insight routes need persisted model rows; the AI route also needs `GEMINI_API_KEY`.
- After creating the Cron Jobs, check their **Runs** pages for imported/skipped counts and verify fixtures appear through `/api/fixtures`.

Do not deploy the backend with the frontend's static hosting. The frontend calls this backend's public URL; visitors do not need accounts or API keys.
