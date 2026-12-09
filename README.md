# DFIS

**Dynamic Football Intelligence System**

A clean rebuild of the football prediction platform. The system's sole prediction objective is to estimate the probabilities of **home win, draw, and away win** as accurately as possible.

## Design principles

- Match evidence, not betting odds, drives every prediction. Odds are prohibited as model inputs.
- Separate data acquisition, domain logic, probability models, API services, and evaluation.
- Keep model calculations deterministic and independently testable.
- Preserve uncertainty; do not treat default priors as learned team strength.
- Evaluate with time-ordered walk-forward backtests and proper scoring rules.
- Never update team strength twice for the same completed match.

## Initial status

This repository is being rebuilt from a new application foundation. Existing production files and database records are not used by this new application.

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

No database migrations or external API integrations are run by the initial scaffold.
