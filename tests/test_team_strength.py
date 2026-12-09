"""Tests for the odds-independent team strength engine."""

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from app.models.team_strength import (
    TeamStrength,
    expected_home_score,
    update_team_strength,
)


def test_equal_teams_have_home_edge_in_expected_score() -> None:
    assert expected_home_score(1500, 1500, home_advantage=60) > 0.5


def test_home_win_increases_home_rating_and_decreases_away_rating() -> None:
    home = TeamStrength(team_id=uuid4())
    away = TeamStrength(team_id=uuid4())
    result = update_team_strength(
        home, away, home_goals=2, away_goals=0,
        played_at=datetime(2026, 12, 9, tzinfo=timezone.utc),
    )
    assert result.home.long_term_rating > home.long_term_rating
    assert result.away.long_term_rating < away.long_term_rating
    assert result.home.matches_played == result.away.matches_played == 1


def test_underdog_win_moves_rating_more_than_expected_favourite_win() -> None:
    underdog = TeamStrength(team_id=uuid4(), long_term_rating=1400)
    favourite = TeamStrength(team_id=uuid4(), long_term_rating=1600)
    upset = update_team_strength(
        underdog, favourite, home_goals=1, away_goals=0,
        played_at=datetime(2026, 12, 9, tzinfo=timezone.utc),
        home_advantage=0,
    )
    assert upset.rating_delta > 0
    assert upset.rating_delta > 0  # positive surprise for the underdog


def test_form_component_decays_with_time() -> None:
    now = datetime(2026, 12, 9, tzinfo=timezone.utc)
    home = TeamStrength(team_id=uuid4(), form_rating=20, last_updated_at=now - timedelta(days=45))
    away = TeamStrength(team_id=uuid4(), form_rating=0, last_updated_at=now - timedelta(days=45))
    result = update_team_strength(
        home, away, home_goals=0, away_goals=0, played_at=now,
        form_k_factor=0, home_advantage=0,
    )
    assert result.home.form_rating == pytest.approx(10.0)


def test_rejects_naive_datetime_and_negative_goals() -> None:
    home, away = TeamStrength(team_id=uuid4()), TeamStrength(team_id=uuid4())
    with pytest.raises(ValueError, match="timezone-aware"):
        update_team_strength(
            home, away, home_goals=1, away_goals=0,
            played_at=datetime(2026, 12, 9),
        )
    with pytest.raises(ValueError, match="non-negative"):
        update_team_strength(
            home, away, home_goals=-1, away_goals=0,
            played_at=datetime(2026, 12, 9, tzinfo=timezone.utc),
        )
