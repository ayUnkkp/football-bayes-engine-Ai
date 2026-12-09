# Deploy the central DFIS backend

The frontend is static and can remain on GitHub Pages. Deploy this FastAPI service separately as one public web service.

## Container

The repository includes a Dockerfile. Configure the hosting service to build from the repository root and expose the container's HTTP port. The process binds to `0.0.0.0` and uses the platform-provided `PORT` value.

## Required backend secrets

Set these as private environment variables in the backend hosting dashboard:

- `SUPABASE_URL`
- `SUPABASE_SERVICE_ROLE_KEY`

Set `API_FOOTBALL_KEY` only on the backend when provider ingestion is enabled. Never put any of these values in GitHub Pages settings, browser JavaScript, or public build artifacts.

Recommended non-secret settings:

- `DFIS_ENVIRONMENT=production`
- `DFIS_CORS_ORIGINS=https://ayunkkp.github.io` (replace with the exact deployed frontend origin)
- `DFIS_API_DAILY_REQUEST_BUDGET=100`
- `DFIS_API_BUDGET_DB_PATH=/data/dfis_request_budget.sqlite3`

## Persistent quota ledger

The API-Football budget ledger is SQLite-backed. Attach a persistent volume mounted at `/data` and set `DFIS_API_BUDGET_DB_PATH=/data/dfis_request_budget.sqlite3`. Run a single backend instance until the quota ledger is moved to a shared transactional database; separate ephemeral instances would not share a local SQLite file.

## Database setup

Apply `supabase/migrations/0002_public_read_models.sql` in the Supabase SQL editor or through the Supabase migration workflow. The migration creates the DFIS-owned prediction and team-strength read models and allows public SELECT only. Writes remain backend-only through the service-role credential.

## Smoke checks

After deployment:

- `GET /health` should return `{"status":"ok",...}`.
- `GET /api/fixtures` should return a JSON object with `items` and `count`.
- Prediction and team-strength routes return 404 until the model pipeline has persisted corresponding rows.

Do not deploy the backend with the frontend's static hosting. The frontend calls this backend's public URL; visitors do not need accounts or API keys.
