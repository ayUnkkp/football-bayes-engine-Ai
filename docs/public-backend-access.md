# Public website and central backend

## Visitor experience

DFIS is designed as a public, read-only prediction website:

- No registration or login.
- No visitor-supplied API key.
- No visitor-side calls to API-Football.
- The browser reads DFIS-owned API responses and shared cached data.

The absence of a login system is intentional. Public access does not mean that visitors can trigger arbitrary provider requests or write to the data store.

## Secret boundary

The API-Football key belongs exclusively to the DFIS backend.

- Local development: a developer may place the key in an untracked `.env` file.
- Production: configure `API_FOOTBALL_KEY` as a secret environment variable in the backend hosting platform.
- Never put the key in GitHub Pages build variables, browser JavaScript, a public API response, or a committed file.

The FastAPI application creates one provider client during its lifespan and stores it on the backend application state. Starting the public website does not make an API-Football request. If no backend key is configured, the public health endpoint still works.

## Shared usage and quota

A page view must read already-ingested DFIS data; it must not call API-Football. Provider requests belong to the shared ingestion process and are governed by the global request budget.

The current request-budget ledger is SQLite-backed. Until it is moved to a shared database suitable for multiple replicas, deploy the backend as one instance with persistent storage. Do not horizontally scale multiple instances with separate local disks: each independent ledger could enforce its own quota and multiply the effective provider request budget.

## Frontend connection

GitHub Pages serves static files; it does not run the FastAPI backend. The frontend and backend are deployed separately. The backend's `DFIS_CORS_ORIGINS` setting controls which browser origins may read the public API. The default includes the current GitHub Pages origin and common local frontend development origins.

CORS is a browser policy, not an authentication mechanism. Public read endpoints remain publicly accessible by design. Write and ingestion controls must remain server-side and must not be exposed as unauthenticated public routes.
