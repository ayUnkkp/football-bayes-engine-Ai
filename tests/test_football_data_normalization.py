"""Tests for football-data.org match normalization."""

import pytest

from app.data.normalization.fixtures import normalize_football_data_match
from app.domain.enums import CompetitionType, MatchStatus


def match_payload(status="SCHEDULED", home_score=None, away_score=None):
    return {
        "id": 71,
        "utcDate": "2026-12-12T15:00:00Z",
        "status": status,
        "competition": {
            "id": 2021,
            "name": "Premier League",
            "area": {"name": "England"},
        },
        "season": {"startDate": "2026-08-15", "endDate": "2027-05-30"},
        "homeTeam": {"name": "Fulham"},
        "awayTeam": {"name": "Brentford"},
        "score": {"fullTime": {"home": home_score, "away": away_score}},
    }


def test_normalizes_scheduled_match_and_canonical_competition_name():
    fixture = normalize_football_data_match(
        match_payload(), competition_code="PL", competition_name="Premier League"
    )

    assert fixture.provider_match_id == "71"
    assert fixture.league_id == 2021
    assert fixture.season == "2026"
    assert fixture.status == MatchStatus.SCHEDULED
    assert fixture.competition_type == CompetitionType.LEAGUE
    assert fixture.home_team_name == "Fulham"
    assert fixture.home_score is None


def test_normalizes_finished_champions_league_match():
    fixture = normalize_football_data_match(
        match_payload("FINISHED", 2, 1),
        competition_code="CL",
        competition_name="UEFA Champions League",
    )

    assert fixture.status == MatchStatus.FINISHED
    assert fixture.competition_type == CompetitionType.CUP
    assert (fixture.home_score, fixture.away_score) == (2, 1)


def test_rejects_finished_match_without_full_time_scores():
    with pytest.raises(ValueError, match="final scores"):
        normalize_football_data_match(
            match_payload("FINISHED"),
            competition_code="PL",
            competition_name="Premier League",
        )


def test_rejects_unknown_match_status():
    with pytest.raises(ValueError, match="Unsupported"):
        normalize_football_data_match(
            match_payload("UNKNOWN"),
            competition_code="PL",
            competition_name="Premier League",
        )
