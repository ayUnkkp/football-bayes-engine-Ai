# Deploy the DFIS public website

The first DFIS website is a static, dependency-free frontend in `frontend/`. It can be hosted on GitHub Pages. FastAPI remains a separate backend service.

## GitHub Pages setup

1. In the repository, open **Settings → Pages**.
2. Under **Build and deployment**, choose **GitHub Actions** as the source.
3. Keep the new dashboard changes on `dfis-rebuild`. The `Deploy DFIS website` workflow preserves `main`'s existing `index.html` at the root and publishes the new dashboard under `/dfis-rebuild/`.
4. The existing main site remains at `https://ayUnkkp.github.io/football-bayes-engine-Ai/`; the new dashboard is at `https://ayUnkkp.github.io/football-bayes-engine-Ai/dfis-rebuild/`.

The workflow publishes both static entry points. It does not deploy FastAPI, connect a database, or run data ingestion.

## Connect the backend

After the FastAPI service is deployed, edit `frontend/config.js` and set `apiBaseUrl` to its public HTTPS origin, with no `/api` suffix. For example:

```js
window.DFIS_CONFIG = {
  apiBaseUrl: "https://your-dfis-api.example.com"
};
```

Commit that public URL to `dfis-rebuild` and let GitHub Pages redeploy. A backend URL is public configuration; never put `API_FOOTBALL_KEY`, `SUPABASE_SERVICE_ROLE_KEY`, or any other secret in `frontend/`, GitHub Pages variables, or browser code.

The backend's `DFIS_CORS_ORIGINS` must include the exact Pages origin, usually `https://ayunkkp.github.io`. CORS allows browsers to read the public API; it does not make the endpoint private.

## What the first website can show

- Fixtures returned by `GET /api/fixtures` for the past 14 days and next 120 days (maximum 200 records).
- A match's saved prediction from `GET /api/matches/{match_id}/prediction`.
- Both teams' saved strength states from `GET /api/teams/{team_id}/strength`.
- Competition counts derived from the fixture response.

The dashboard reports when it last checked the API. The current backend does not expose a database-ingestion timestamp or a complete coverage endpoint, so it labels data freshness as unreported and calls the competition counts response coverage. It does not calculate or fabricate predictions in the browser. Until records have been synced and forecast snapshots saved, the site shows an explicit empty state.

## Current backend readiness

The read endpoints are present, but the repository does not yet include a production ingestion worker or a process that persists prediction and team-strength snapshots. Deploying the static site alone therefore produces a useful connected or preview state, not a populated live prediction dashboard. See [backend deployment](deploy-backend.md) and [prediction design](prediction-design.md) for the remaining backend work.
