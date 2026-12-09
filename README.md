# DFIS

**Dynamic Football Intelligence System**

A clean rebuild of a football prediction platform. Its primary objective is to estimate **home win, draw, and away win** probabilities as accurately as possible.

## Prediction principles

- Football evidence is the primary signal: team strength, attack/defence, home advantage, recent form, lineups, schedule, and match statistics.
- Betting odds are permitted only as a **secondary reference**, never as the dominant prediction signal.
- Keep two probability tracks: model-only probabilities and odds-informed probabilities. Never overwrite the model-only forecast.
- Convert odds to implied probabilities with margin removal before comparison.
- Odds influence must be configurable, capped, logged, and testable. The market reference must never silently override the football model.
- Measure whether odds-informed forecasts actually improve out-of-sample results; disable the adjustment if they do not.
- Separate data acquisition, domain logic, probability models, API services, and evaluation.
- Keep calculations deterministic and independently testable.
- Preserve uncertainty; do not treat default priors as learned team strength.
- Evaluate with time-ordered walk-forward backtests and proper scoring rules.
- Never update team strength twice for the same completed match.

## Configure API-Football

1. Copy `.env.example` to a new file named `.env` in the project root.
2. Open `.env` and paste your **newly rotated API-Football key** after `API_FOOTBALL_KEY=`.
3. Save the file. The application reads this value on the backend.
4. Never commit `.env`, upload it to GitHub, or expose the key in frontend code.

Example (placeholder only):

```env
API_FOOTBALL_KEY=PASTE_YOUR_PRIVATE_KEY_HERE
API_FOOTBALL_BASE_URL=https://v3.football.api-sports.io
DFIS_API_DAILY_REQUEST_BUDGET=100
```

The `.env` file is excluded by `.gitignore`. The tracked `.env.example` contains an empty slot and safe defaults only.


## Shared API request budget

All API-Football clients use the same local SQLite ledger at
`data/dfis_request_budget.sqlite3` by default. Reservations are atomic across
concurrent workers, charged against a UTC calendar day, and retained after
dispatch even when the network request fails. A reservation can be released
only before dispatch. The database is local runtime state and is excluded from Git.

- `DFIS_API_DAILY_REQUEST_BUDGET`: global daily cap (default: 100).
- `DFIS_API_MINUTE_REQUEST_LIMIT`: optional per-minute cap; leave blank until
  the account's actual provider limit is known.
- `DFIS_API_BUDGET_DB_PATH`: persistent ledger path.

The provider's `status` endpoint is excluded from the request budget because it
is documented as quota-free. Provider response headers are still captured for
monitoring. A request is charged immediately before dispatch; failed or
rate-limited dispatched requests are not refunded.

## Development

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -e ".[dev]"
cp .env.example .env
uvicorn app.main:app --reload
```

Health check: `GET /health`

Run tests:

```bash
pytest
```

## Planned architecture

- `app/api`: HTTP interface
- `app/core`: configuration and cross-cutting infrastructure
- `app/domain`: canonical domain entities and contracts
- `app/data`: providers, normalization, repositories, validation
- `app/models`: team strength and goal/outcome probability models
- `app/engines`: pre-match, live, and post-match orchestration
- `app/evaluation`: walk-forward backtesting, metrics, calibration
- `tests`: unit and integration tests

## Prediction pipeline

1. Build a model-only forecast from football data.
2. Independently calculate a de-vigged market-implied reference when odds are available.
3. Produce an optional odds-informed forecast using a bounded adjustment.
4. Store and expose both forecasts, their inputs, and the size of the adjustment.
5. Compare both tracks in walk-forward evaluation using log loss, Brier score, accuracy, and calibration.

No database migrations or external API integrations are run by the initial scaffold.
