# Deploy the central DFIS backend

The frontend is static and can remain on GitHub Pages. Deploy this FastAPI service separately as one public web service.

## Container

The repository includes a Dockerfile. Configure the hosting service to build from the repository root and expose the container's HTTP port. The process binds to `0.0.0.0` and uses the platform-provided `PORT` value.

## Required backend secrets

Set these as private environment variables in the backend hosting dashboard:

- `SUPABASE_URL`
- `SUPABASE_SERVICE_ROLE_KEY`
- `GEMINI_API_KEY` (optional; enables cached AI commentary for matches with a saved DFIS prediction)

Set `API_FOOTBALL_KEY` only on the backend when provider ingestion is enabled. Never put any of these values in GitHub Pages settings, browser JavaScript, or public build artifacts.

Recommended non-secret settings:

- `DFIS_ENVIRONMENT=production`
- `DFIS_CORS_ORIGINS=https://ayunkkp.github.io` (replace with the exact deployed frontend origin)
- `DFIS_API_DAILY_REQUEST_BUDGET=100`
- `DFIS_API_BUDGET_DB_PATH=/data/dfis_request_budget.sqlite3`
- `DFIS_GEMINI_MODEL=gemini-3.8-flash` (optional; choose a model enabled for your Gemini API project)

## Persistent quota ledger

The API-Football budget ledger is SQLite-backed. Attach a persistent volume mounted at `/data` and set `DFIS_API_BUDGET_DB_PATH=/data/dfis_request_budget.sqlite3`. Run a single backend instance until the quota ledger is moved to a shared transactional database; separate ephemeral instances would not share a local SQLite file.

## Database setup

The migrations in this repository assume the canonical `public.competitions`, `public.teams`, and `public.matches` tables already exist. They do not create or import the legacy/core schema.

1. Confirm the canonical tables and the columns used by the backend are present in the existing Supabase project.
2. Before applying migration `0001_require_match_competition.sql`, check for matches without a competition:

   ```sql
   select count(*) from public.matches where competition_id is null;
   ```

   Resolve any such rows explicitly before continuing. Migration 0001 deliberately fails when unresolved rows exist.
3. Apply migrations `0001_require_match_competition.sql` through `0004_match_ai_insights.sql` in numeric order, using the Supabase SQL editor or the project's migration workflow.

Migration 0002 creates the DFIS-owned prediction and team-strength read models and permits public SELECT only. Migration 0003 adds backend-managed provider competition mappings. Writes remain backend-only through the service-role credential.

The prediction and strength tables are empty until a server-side model pipeline writes snapshots. The fixture API reads canonical rows that already exist; deployment does not import historical or upcoming fixtures by itself. Gemini commentary is generated on first request for a stored prediction, then cached against that prediction snapshot. It uses only stored DFIS probabilities, expected goals and available team-strength values; it does not fetch team news and never changes the numerical prediction. Requests consume Gemini API quota, so add the key only after setting usage limits in Google AI Studio. The key stays in Render's backend environment variables.

## Smoke checks

After deployment:

- `GET /health` should return `{"status":"ok",...}`.
- `GET /api/fixtures` should return a JSON object with `items` and `count`.
- Prediction, team-strength and AI-insight routes need persisted model rows; the AI route also needs `GEMINI_API_KEY`.

Do not deploy the backend with the frontend's static hosting. The frontend calls this backend's public URL; visitors do not need accounts or API keys.
