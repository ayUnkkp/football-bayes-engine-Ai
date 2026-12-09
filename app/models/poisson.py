"""Independent Poisson score model for pre-match 1X2 probabilities."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite


@dataclass(frozen=True, slots=True)
class PoissonPrediction:
    lambda_home: float
    lambda_away: float
    probability_home: float
    probability_draw: float
    probability_away: float
    score_matrix: tuple[tuple[float, ...], ...]

    @property
    def most_likely_score(self) -> tuple[int, int]:
        return max(
            (
                (home_goals, away_goals)
                for home_goals, row in enumerate(self.score_matrix)
                for away_goals, _ in enumerate(row)
            ),
            key=lambda score: self.score_matrix[score[0]][score[1]],
        )


def poisson_pmf(rate: float, max_goals: int) -> tuple[float, ...]:
    """Return P(X=k), k=0..max_goals, using a stable recurrence."""
    if not isfinite(rate) or rate < 0:
        raise ValueError("Poisson rate must be finite and non-negative")
    if max_goals < 0:
        raise ValueError("max_goals must be non-negative")

    probabilities = [exp(-rate)]
    for goals in range(1, max_goals + 1):
        probabilities.append(probabilities[-1] * rate / goals)
    return tuple(probabilities)


def predict_match(
    *,
    league_home_goal_average: float,
    league_away_goal_average: float,
    home_attack: float,
    away_defence_concession: float,
    away_attack: float,
    home_defence_concession: float,
    home_advantage_multiplier: float = 1.0,
    max_goals: int = 10,
) -> PoissonPrediction:
    """Build a normalized score matrix and derive home/draw/away probabilities.

    Attack and defensive-concession values are positive multiplicative factors:
    1.0 is league average, above 1.0 increases expected goals, below 1.0 lowers it.
    Defensive-concession above 1.0 therefore means a weaker defence.
    """
    inputs = {
        "league_home_goal_average": league_home_goal_average,
        "league_away_goal_average": league_away_goal_average,
        "home_attack": home_attack,
        "away_defence_concession": away_defence_concession,
        "away_attack": away_attack,
        "home_defence_concession": home_defence_concession,
        "home_advantage_multiplier": home_advantage_multiplier,
    }
    for name, value in inputs.items():
        if not isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and greater than zero")
    if max_goals < 1:
        raise ValueError("max_goals must be at least 1")

    lambda_home = (
        league_home_goal_average
        * home_attack
        * away_defence_concession
        * home_advantage_multiplier
    )
    lambda_away = (
        league_away_goal_average
        * away_attack
        * home_defence_concession
    )
    home_distribution = poisson_pmf(lambda_home, max_goals)
    away_distribution = poisson_pmf(lambda_away, max_goals)

    raw_matrix = tuple(
        tuple(home_probability * away_probability for away_probability in away_distribution)
        for home_probability in home_distribution
    )
    retained_mass = sum(sum(row) for row in raw_matrix)
    if retained_mass <= 0 or not isfinite(retained_mass):
        raise ArithmeticError("Poisson score matrix could not be normalized")

    matrix = tuple(
        tuple(value / retained_mass for value in row)
        for row in raw_matrix
    )
    probability_home = sum(
        matrix[home_goals][away_goals]
        for home_goals in range(max_goals + 1)
        for away_goals in range(max_goals + 1)
        if home_goals > away_goals
    )
    probability_draw = sum(
        matrix[goals][goals] for goals in range(max_goals + 1)
    )
    probability_away = sum(
        matrix[home_goals][away_goals]
        for home_goals in range(max_goals + 1)
        for away_goals in range(max_goals + 1)
        if home_goals < away_goals
    )

    return PoissonPrediction(
        lambda_home=lambda_home,
        lambda_away=lambda_away,
        probability_home=probability_home,
        probability_draw=probability_draw,
        probability_away=probability_away,
        score_matrix=matrix,
    )
