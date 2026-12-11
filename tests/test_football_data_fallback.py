"""Tests for the football-data.org schedule fallback."""

from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.jobs import football_data_fallback as fallback
from app.jobs import sync_fixtures
from app.data.providers.espn import ESPNError


MATCH = {
    "id": 71,
    "utcDate": "2026-12-12T15:00:00Z",
    "status": "SCHEDULED",
    "competition": {"id": 2021, "area": {"name": "England"}},
    "season": {"startDate": "2026-08-15"},
    "homeTeam": {"name": "Fulham"},
    "awayTeam": {"name": "Brentford"},
    "score": {"fullTime": {"home": None, "away": None}},
}


@pytest.mark.asyncio
async def test_fallback_fetches_only_mapped_competition_and_ingests(monkeypatch):
    requested = []

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def matches(self, code, *, start, end):
            requested.append((code, start, end))
            return [MATCH]

    class FakeIngestion:
        def ingest_normalized_records(self, records):
            self.records = records
            return SimpleNamespace(received=1, imported=1, skipped=0)

    monkeypatch.setattr(fallback, "FootballDataClient", lambda settings: FakeClient())
    ingestion = FakeIngestion()
    settings = Settings(_env_file=None, football_data_key=SecretStr("test-token"))

    imported = await fallback.sync_football_data_competition(
        settings,
        espn_slug="eng.1",
        competition_name="Premier League",
        start=date(2026, 12, 1),
        end=date(2027, 4, 30),
        ingestion=ingestion,
    )

    assert imported == 1
    assert requested == [("PL", date(2026, 12, 1), date(2027, 4, 30))]
    assert ingestion.records[0].competition_name == "Premier League"
    assert ingestion.records[0].provider_match_id == "71"


@pytest.mark.asyncio
async def test_fallback_rejects_unmapped_competitions():
    settings = Settings(_env_file=None, football_data_key=SecretStr("test-token"))

    result = await fallback.sync_football_data_competition(
        settings,
        espn_slug="eng.fa",
        competition_name="FA Cup",
        start=date(2026, 12, 1),
        end=date(2027, 4, 30),
        ingestion=object(),
    )

    assert result is None


@pytest.mark.asyncio
async def test_schedule_switches_to_free_provider_after_espn_failure(monkeypatch):
    calls = []

    class FailedEspn:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def scoreboard(self, *_args, **_kwargs):
            raise ESPNError("blocked")

    async def free_fallback(_settings, **kwargs):
        calls.append(kwargs)
        return 2

    monkeypatch.setattr(sync_fixtures, "ESPNClient", lambda **_kwargs: FailedEspn())
    monkeypatch.setattr(sync_fixtures, "sync_football_data_competition", free_fallback)
    settings = Settings(
        _env_file=None,
        football_data_key=SecretStr("test-token"),
        espn_soccer_leagues="eng.1=Premier League",
        sync_lookahead_days=30,
    )

    imported = await sync_fixtures._sync_espn(
        settings,
        object(),
        now=datetime(2026, 12, 11, tzinfo=timezone.utc),
        live_only=False,
        db=object(),
        football_data_ingestion=object(),
    )

    assert imported == 2
    assert len(calls) == 1
    assert calls[0]["espn_slug"] == "eng.1"
    assert calls[0]["competition_name"] == "Premier League"
