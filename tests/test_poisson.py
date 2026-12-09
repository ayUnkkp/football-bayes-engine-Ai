"""Tests for Poisson score matrix and 1X2 probability calculations."""

import pytest

from app.models.poisson import poisson_pmf, predict_match


def test_poisson_pmf_is_a_probability_distribution_with_truncated_tail():
    values = poisson_pmf(1.5, 12)

    assert all(value >= 0 for value in values)
    assert sum(values) < 1
    assert sum(values) > 0.999


def test_symmetric_match_has_symmetric_win_probabilities():
    result = predict_match(
        league_home_goal_average=1.4,
        league_away_goal_average=1.4,
        home_attack=1.0,
        away_defence_concession=1.0,
        away_attack=1.0,
        home_defence_concession=1.0,
        max_goals=12,
    )

    assert result.probability_home == pytest.approx(result.probability_away)
    assert result.probability_home + result.probability_draw + result.probability_away == pytest.approx(1)
    assert sum(sum(row) for row in result.score_matrix) == pytest.approx(1)


def test_stronger_home_attack_increases_home_win_probability():
    baseline = predict_match(
        league_home_goal_average=1.45,
        league_away_goal_average=1.15,
        home_attack=1.0,
        away_defence_concession=1.0,
        away_attack=1.0,
        home_defence_concession=1.0,
    )
    stronger = predict_match(
        league_home_goal_average=1.45,
        league_away_goal_average=1.15,
        home_attack=1.25,
        away_defence_concession=1.0,
        away_attack=1.0,
        home_defence_concession=1.0,
    )

    assert stronger.lambda_home > baseline.lambda_home
    assert stronger.probability_home > baseline.probability_home


def test_invalid_rates_are_rejected():
    with pytest.raises(ValueError, match="greater than zero"):
        predict_match(
            league_home_goal_average=0,
            league_away_goal_average=1.1,
            home_attack=1,
            away_defence_concession=1,
            away_attack=1,
            home_defence_concession=1,
        )
