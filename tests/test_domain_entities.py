"""Validation tests for canonical football entities."""

from datetime import datetime, timezone
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.domain.entities import Match, Team
from app.domain.enums import MatchStatus


def make_match(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "competition_id": uuid4(),
        "kickoff_at": datetime(2026, 12, 10, 19, 0, tzinfo=timezone.utc),
        "home_team_id": uuid4(),
        "away_team_id": uuid4(),
        "status": MatchStatus.SCHEDULED,
    }
    payload.update(overrides)
    return payload


def test_team_uses_canonical_name() -> None:
    team = Team(canonical_name="Bayern Munich")
    assert team.canonical_name == "Bayern Munich"


def test_match_converts_kickoff_to_utc() -> None:
    match = Match(**make_match())
    assert match.kickoff_at.utcoffset().total_seconds() == 0


def test_match_rejects_same_home_and_away_team() -> None:
    team_id = uuid4()
    with pytest.raises(ValidationError):
        Match(**make_match(home_team_id=team_id, away_team_id=team_id))


def test_match_rejects_only_one_score() -> None:
    with pytest.raises(ValidationError):
        Match(**make_match(home_score=2))


def test_finished_match_requires_scores() -> None:
    with pytest.raises(ValidationError):
        Match(**make_match(status=MatchStatus.FINISHED))


def test_finished_match_accepts_zero_zero() -> None:
    match = Match(**make_match(
        status=MatchStatus.FINISHED, home_score=0, away_score=0
    ))
    assert match.home_score == 0
    assert match.away_score == 0
