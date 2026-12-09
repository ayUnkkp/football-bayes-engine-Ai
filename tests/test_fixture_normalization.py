"""Tests for API-Football fixture normalization."""

from datetime import datetime, timezone

import pytest

from app.data.normalization.fixtures import normalize_api_football_fixture
from app.domain.enums import MatchStatus


def fixture_payload(status="NS", home_goals=None, away_goals=None):
    return {
        "fixture": {
            "id": 12345,
            "date": "2026-12-10T20:00:00+01:00",
            "status": {"short": status},
        },
        "league": {
            "id": 135,
            "name": "Serie A",
            "country": "Italy",
            "season": 2026,
            "type": "League",
        },
        "teams": {
            "home": {"name": "Bologna", "country": "Italy"},
            "away": {"name": "Milan", "country": "Italy"},
        },
        "goals": {"home": home_goals, "away": away_goals},
    }


def test_normalizes_scheduled_fixture_and_utc_kickoff():
    result = normalize_api_football_fixture(fixture_payload())

    assert result.provider_match_id == "12345"
    assert result.kickoff_at == datetime(2026, 12, 10, 19, 0, tzinfo=timezone.utc)
    assert result.status == MatchStatus.SCHEDULED
    assert result.competition_name == "Serie A"
    assert result.home_team_name == "Bologna"
    assert result.away_team_name == "Milan"


def test_normalizes_finished_fixture_with_score():
    result = normalize_api_football_fixture(
        fixture_payload(status="FT", home_goals=2, away_goals=1)
    )

    assert result.status == MatchStatus.FINISHED
    assert (result.home_score, result.away_score) == (2, 1)


def test_rejects_finished_fixture_without_score():
    with pytest.raises(ValueError, match="final scores"):
        normalize_api_football_fixture(fixture_payload(status="FT"))


def test_rejects_unknown_status_instead_of_guessing():
    with pytest.raises(ValueError, match="Unsupported"):
        normalize_api_football_fixture(fixture_payload(status="MYSTERY"))


def test_rejects_naive_kickoff_datetime():
    payload = fixture_payload()
    payload["fixture"]["date"] = "2026-12-10T20:00:00"

    with pytest.raises(ValueError, match="timezone"):
        normalize_api_football_fixture(payload)
