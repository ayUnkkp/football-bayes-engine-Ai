# API-Football integration

DFIS uses API-Football v3 as its first structured football-data provider.

## Configuration

Set these values in the backend environment (never in browser code):

- `API_FOOTBALL_KEY`: API key, stored as a secret.
- `API_FOOTBALL_BASE_URL`: defaults to `https://v3.football.api-sports.io`.
- `DFIS_API_DAILY_REQUEST_BUDGET`: DFIS internal daily ceiling; defaults to 100.

Copy `.env.example` to `.env` and replace the placeholder locally. Do not commit `.env` or send the key in chat.

## Adapter

`app.data.providers.api_football.ApiFootballClient` is an async HTTP adapter.
It provides `status()`, `fixtures()`, `fixtures_for_date()` and `live_fixtures()`.
The response preserves the provider's raw response records, pagination metadata,
and quota headers so later normalization and budget services can make informed decisions.

The client does not retry 429 responses. Blind retries can waste quota or trigger
provider protections. HTTP errors and provider-level payload errors are explicit.

Example:

```python
from app.data.providers.api_football import ApiFootballClient

async with ApiFootballClient() as api:
    status = await api.status()
    matches = await api.fixtures_for_date("2026-12-10")
```

## Important boundaries

This commit provides the HTTP adapter, not the complete ingestion runtime.
Persistent quota accounting, scheduling, raw-payload storage, canonical normalization,
and exactly-once match processing remain separate implementation steps.
The free plan currently advertises 100 requests/day and 10 requests/minute;
DFIS must reserve capacity centrally before production polling is enabled.
