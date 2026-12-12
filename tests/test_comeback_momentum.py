import math
from types import SimpleNamespace

from comeback_momentum import comeback_features


def test_recent_consecutive_goals_raise_momentum_and_opponent_vulnerability():
    events = [
        {"type": "goal", "side_key": "AWAY", "clock": "52'"},
        {"type": "goal", "side_key": "AWAY", "clock": "60'"},
    ]
    state = SimpleNamespace(tags=[], score_state="TRAILING_1", spd=0.0)
    result = comeback_features(
        62, events,
        {"shots_h": 5, "sot_h": 2, "corners_h": 2,
         "shots_a": 10, "sot_a": 5, "corners_a": 4},
        state, state,
    )
    assert result["goal_momentum_a"] > result["goal_momentum_h"]
    assert result["recent_goals_12m_a"] == 2
    assert result["defensive_vulnerability_h"] > result["defensive_vulnerability_a"]
    assert result["momentum_multiplier_a"] > 1.0
    assert result["momentum_multiplier_h"] < 1.0


def test_old_goals_decay_and_multipliers_are_bounded():
    events = [{"type": "goal", "side_key": "AWAY", "clock": "20'"}]
    state = SimpleNamespace(tags=[], score_state="EVEN", spd=0.0)
    result = comeback_features(80, events, {}, state, state)
    assert result["goal_momentum_a"] == 0.0
    assert 0.85 <= result["momentum_multiplier_h"] <= 1.20
    assert 0.85 <= result["momentum_multiplier_a"] <= 1.20


def test_missing_or_unrecognized_goal_events_are_neutral():
    state = SimpleNamespace(tags=[], score_state="EVEN", spd=0.0)
    result = comeback_features(50, [], {}, state, state)
    assert result["goal_momentum_h"] == 0.0
    assert result["goal_momentum_a"] == 0.0
    assert result["momentum_multiplier_h"] == 1.0
    assert result["momentum_multiplier_a"] == 1.0
