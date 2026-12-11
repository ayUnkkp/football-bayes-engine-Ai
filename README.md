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

## Public calculation methodology

DFIS publishes its mathematical methodology so that users can inspect how its estimates are formed. The distinction below is important: **implemented calculations** are described as current behavior; **planned probability calculations** are design targets and are not represented as already running.

### 1. Current implementation: team-strength rating

The current team-strength engine is an odds-independent, Elo-style update. Each team has a long-term rating (R^{long}) and a short-term form component (R^{form}). The effective rating used for the next match is:

[
R^{effective}=R^{long}+R^{form}
]

The expected home result (on the Elo 0-to-1 scale) is:

[
E_H=\frac{1}{1+10^{(R_A-R_H-H)/400}}
]

where (R_H) and (R_A) are the teams' effective ratings and (H) is the home-advantage parameter.

The actual result is encoded as:

[
S_H=
\begin{cases}
1 & \text{home win}\\
0.5 & \text{draw}\\
0 & \text{away win}
\end{cases}
\qquad
e=S_H-E_H
]

The current implementation applies a diminishing-returns multiplier for goal difference (d=|G_H-G_A|):

[
M(d)=
\begin{cases}
1 & d=0\\
\displaystyle\frac{2.2\ln(d+1)}{2.2+0.001d} & d>0
\end{cases}
]

The long-term rating change is:

[
\Delta R=K\,M(d)\,e
]

[
R^{long}_{H,new}=R^{long}_{H,old}+\Delta R
\qquad
R^{long}_{A,new}=R^{long}_{A,old}-\Delta R
]

Short-term form decays exponentially. For (t) elapsed days and half-life (h):

[
F_{decayed}=F_{old}\,e^{-\ln(2)t/h}
=F_{old}\,2^{-t/h}
]

Then the new form values are:

[
R^{form}_{H,new}=F_{H,decayed}+K_f e
\qquad
R^{form}_{A,new}=F_{A,decayed}-K_f e
]

Current default parameters in code:

| Parameter | Default | Meaning |
|---|---:|---|
| Initial long-term rating | 1500 | Neutral starting rating; not a learned estimate |
| (K) | 20 | Long-term rating update factor |
| (K_f) | 7 | Short-term form update factor |
| (H) | 60 | Home-advantage rating points |
| (h) | 45 days | Form half-life |

These are transparent starting parameters, not claims of optimal values. They must be assessed with chronological historical testing before being tuned for production.

### 2. Planned outcome model: score probabilities to 1X2

The team-strength engine above is **not yet a complete match-outcome probability model**. The planned next layer estimates expected goals for each team:

- $\lambda_H$: expected home goals
- $\lambda_A$: expected away goals

A candidate score model is Poisson:

[
P(G_H=i)=\frac{e^{-\lambda_H}\lambda_H^i}{i!}
\qquad
P(G_A=j)=\frac{e^{-\lambda_A}\lambda_A^j}{j!}
]

Under a conditional-independence baseline:

[
P(i,j)=P(G_H=i)P(G_A=j)
]

The 1X2 probabilities are then obtained by summing the score matrix:

[
P(H)=\sum_{i>j}P(i,j),\quad
P(D)=\sum_{i=j}P(i,j),\quad
P(A)=\sum_{i<j}P(i,j)
]

The expected-goal rate construction, attack/defence decomposition, competition adjustments, and any correction for dependence between the teams' scores remain to be implemented and validated. Therefore DFIS does not currently claim that this Poisson layer is operational.

### 3. Planned odds reference: de-vigging and bounded blend

Odds are a secondary comparison source, not the model's foundation. For decimal odds (o_k), raw implied probabilities are:

[
q_k=\frac{1}{o_k}
]

A simple proportional margin-removal method normalizes them:

[
P^{market}_k=\frac{q_k}{\sum_r q_r}
]

If later validated as useful, a separate odds-informed forecast may be calculated as:

[
P^{informed}_k=(1-w)P^{model}_k+wP^{market}_k
]

where (0\leq w\leq w_{max}$. The model-only probabilities remain unchanged and are always stored separately. The initial production weight is (w=0); missing, stale, incomplete, or unreliable odds also imply (w=0). A non-zero weight may only be selected using past training/validation data and retained if it improves chronological out-of-sample evaluation.

### 4. Evaluation and safeguards

DFIS is designed to evaluate probability quality rather than betting returns. Planned evaluation includes:

- **Multiclass log loss:** $-\frac{1}{N}\sum_n\log p_{n,y_n}$.
- **Multiclass Brier score:** $\frac{1}{N}\sum_n\sum_{k\in\{H,D,A\}}(p_{n,k}-y_{n,k})^2$, where $y$ is the one-hot observed outcome.
- **Calibration:** compare predicted probability ranges with observed outcome frequencies.
- **Accuracy:** report the most-probable class hit rate as a secondary metric.

Backtests must be chronological (walk-forward), use only information available before each prediction timestamp, and keep post-kickoff information out of archived pre-match forecasts. Completed matches must update team strength exactly once. Metrics and parameter choices must be reported on held-out periods; no formula or parameter is considered accurate merely because it looks mathematically reasonable.

## Public website and central backend

DFIS is designed as a public read-only website: visitors do not register, log in, or provide an API key. The browser reads DFIS-owned data from the central backend. It never calls API-Football directly.

Provider keys are **backend-only secrets**. For local development, place them in an untracked `.env` file; in production, configure `FOOTBALL_DATA_KEY` in the backend host's secret environment variables for the free ESPN schedule fallback. `API_FOOTBALL_KEY` is optional and used only when API-Football enrichment/fallback is enabled. Never put provider keys in GitHub Pages build variables, frontend JavaScript, public responses, or committed files.

The new static frontend in `frontend/` is published at `/dfis-rebuild/` so the existing main-branch site can remain at the Pages root. FastAPI must be deployed separately as the central backend. See [frontend deployment](docs/deploy-frontend.md) for Pages setup, [backend deployment](docs/deploy-backend.md), and [the public backend design](docs/public-backend-access.md) for the secret boundary, shared quota behavior, and CORS configuration.

### Local backend configuration

Copy `.env.example` to `.env` in the project root and set `FOOTBALL_DATA_KEY` in that local backend-only file. This is for development by the project maintainer, not a setup step for visitors. The `.env` file is excluded by `.gitignore`; the tracked `.env.example` contains empty slots only.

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

## Public read-only API

The FastAPI service exposes anonymous read-only endpoints. Browsers never receive the API-Football key and public requests never trigger provider calls.

- `GET /health` — service health.
- `GET /api/fixtures` — canonical fixtures, optionally filtered with timezone-aware `from_date`, `to_date`, `status`, and bounded `limit` parameters.
- `GET /api/matches/{match_id}/prediction` — latest persisted prediction snapshot.
- `GET /api/matches/{match_id}/insight` — Gemini commentary generated from and cached against the latest persisted prediction.
- `GET /api/teams/{team_id}/strength` — latest persisted dynamic team-strength state.

After confirming the canonical `competitions`, `teams`, and `matches` tables exist and repairing any matches with a null `competition_id`, apply migrations `0001_require_match_competition.sql` through `0008_incremental_team_learning.sql` in order. Migration 0007 creates provider-aware team-by-match facts and resumable history cursors. Migration 0008 bootstraps compact team averages from valid past facts and installs an idempotent learner that runs after each schedule/history batch. Prediction endpoints still need persisted forecast snapshots; team strength becomes available after migration 0008 runs. AI insight generation additionally requires the backend-only `GEMINI_API_KEY`; it explains stored probabilities and is cached per prediction snapshot. The DFIS tables use the `dfis_` prefix to avoid colliding with legacy tables. Only the trusted backend service role can write; public users can read ready output. See [the backend deployment guide](docs/deploy-backend.md) for migration checks and Render setup.

For fixture ingestion, create the two Render Cron jobs described in [the backend deployment guide](docs/deploy-backend.md). ESPN is the schedule and match-statistics source. The sync checks ESPN match details first; API-Football is queried for match xG or player ratings only when those fields are missing from ESPN. API-Football duplicates are not persisted, and provider provenance is retained. The daily schedule job progressively backfills historical ESPN results into `dfis_team_match_facts` for later model updates.

Render Cron jobs populate and refresh ESPN fixtures. The frontend polls the public fixture endpoint every minute and displays the provider sync time and source for each match. Prediction and team-strength panels remain empty until a backend model pipeline persists those records.

## Planned architecture

See the [DFIS development roadmap](docs/roadmap.md) for audited implementation
status and the next milestones for persistent team learning, safe data retention,
model monitoring, and AI analysis delivery.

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
