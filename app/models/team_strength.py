"""Transparent, odds-independent team strength updates.

The engine maintains a slow Elo-like rating and a separately decaying short-term
form component. It consumes completed match results only; orchestration is
responsible for ensuring a match is applied exactly once.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from math import exp, log
from uuid import UUID


@dataclass(frozen=True, slots=True)
class TeamStrength:
    """Current strength estimate for one team."""

    team_id: UUID
    long_term_rating: float = 1500.0
    form_rating: float = 0.0
    matches_played: int = 0
    last_updated_at: datetime | None = None

    @property
    def effective_rating(self) -> float:
        """Combined rating used for the next expected-result calculation."""
        return self.long_term_rating + self.form_rating


@dataclass(frozen=True, slots=True)
class StrengthUpdate:
    """The two updated team states and an audit-friendly update summary."""

    home: TeamStrength
    away: TeamStrength
    expected_home_score: float
    actual_home_score: float
    rating_delta: float


def expected_home_score(
    home_rating: float,
    away_rating: float,
    home_advantage: float = 60.0,
) -> float:
    """Return expected home result on the Elo 0..1 scale."""
    exponent = (away_rating - home_rating - home_advantage) / 400.0
    return 1.0 / (1.0 + 10.0**exponent)


def _decay_form(form_rating: float, elapsed_days: float, half_life_days: float) -> float:
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive")
    if elapsed_days <= 0:
        return form_rating
    return form_rating * exp(-log(2.0) * elapsed_days / half_life_days)


def update_team_strength(
    home: TeamStrength,
    away: TeamStrength,
    *,
    home_goals: int,
    away_goals: int,
    played_at: datetime,
    k_factor: float = 20.0,
    form_k_factor: float = 7.0,
    home_advantage: float = 60.0,
    form_half_life_days: float = 45.0,
) -> StrengthUpdate:
    """Update both teams after a completed match.

    Long-term ratings move conservatively. Form captures a smaller, decaying
    component of the same performance residual. No bookmaker data is accepted.
    """
    if home.team_id == away.team_id:
        raise ValueError("home and away teams must be different")
    if home_goals < 0 or away_goals < 0:
        raise ValueError("goals must be non-negative")
    if k_factor <= 0 or form_k_factor < 0:
        raise ValueError("k_factor must be positive and form_k_factor non-negative")
    if played_at.tzinfo is None or played_at.utcoffset() is None:
        raise ValueError("played_at must be timezone-aware")

    played_at = played_at.astimezone(timezone.utc)
    actual = 1.0 if home_goals > away_goals else 0.5 if home_goals == away_goals else 0.0
    expected = expected_home_score(
        home.effective_rating, away.effective_rating, home_advantage
    )
    residual = actual - expected

    # Diminishing returns prevent a single large scoreline from dominating.
    goal_difference = abs(home_goals - away_goals)
    margin_multiplier = log(goal_difference + 1.0) * 2.2 / (
        goal_difference * 0.001 + 2.2
    ) if goal_difference else 1.0
    delta = k_factor * margin_multiplier * residual

    def elapsed_days(previous: datetime | None) -> float:
        if previous is None:
            return 0.0
        if previous.tzinfo is None or previous.utcoffset() is None:
            raise ValueError("stored last_updated_at must be timezone-aware")
        return max(0.0, (played_at - previous.astimezone(timezone.utc)).total_seconds() / 86400)

    home_form = _decay_form(
        home.form_rating, elapsed_days(home.last_updated_at), form_half_life_days
    )
    away_form = _decay_form(
        away.form_rating, elapsed_days(away.last_updated_at), form_half_life_days
    )

    updated_home = TeamStrength(
        team_id=home.team_id,
        long_term_rating=home.long_term_rating + delta,
        form_rating=home_form + form_k_factor * residual,
        matches_played=home.matches_played + 1,
        last_updated_at=played_at,
    )
    updated_away = TeamStrength(
        team_id=away.team_id,
        long_term_rating=away.long_term_rating - delta,
        form_rating=away_form - form_k_factor * residual,
        matches_played=away.matches_played + 1,
        last_updated_at=played_at,
    )
    return StrengthUpdate(
        home=updated_home,
        away=updated_away,
        expected_home_score=expected,
        actual_home_score=actual,
        rating_delta=delta,
    )
