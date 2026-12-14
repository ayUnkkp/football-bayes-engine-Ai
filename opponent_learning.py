"""Opponent-conditioned evidence helpers for DFIS post-match team learning.

Pre-match attack/defence ratings are used to interpret process evidence in context.
The main goal residual stays untouched because it is already measured against the
match's opponent-adjusted pre-match expected goals.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _effective_team_strength(
    matchup: Dict[str, Any],
    side: str,
    dimension: str,
) -> Tuple[float, bool]:
    """Read an as-of-kickoff effective rating, or derive it from its raw value."""
    effective_key = (
        f"{side}_attack_effective"
        if dimension == "attack_strength"
        else f"{side}_defense_weakness_effective"
    )
    effective = _finite_number(matchup.get(effective_key))
    if effective is not None and effective > 0.0:
        return max(0.60, min(1.75, effective)), True

    raw = _finite_number(matchup.get(f"{side}_{dimension}_raw"))
    if raw is None or raw <= 0.0:
        return 1.0, False

    reliability_key = (
        f"{side}_attack_reliability"
        if dimension == "attack_strength"
        else f"{side}_defense_reliability"
    )
    reliability = _finite_number(matchup.get(reliability_key))
    reliability = max(0.0, min(1.0, reliability if reliability is not None else 0.0))
    effective_value = 1.0 + reliability * (raw - 1.0)
    return max(0.60, min(1.75, effective_value)), True


def build_opponent_strength_context(matchup: Dict[str, Any] | None) -> Dict[str, Any]:
    """Build four pre-match difficulty values for attack and defence learning.

    A value above 1 means the opposing unit is stronger than neutral:
    - attack challenge = quality of the opponent's defence;
    - defence challenge = strength of the opponent's attack.
    """
    data = matchup if isinstance(matchup, dict) else {}
    home_attack, home_attack_known = _effective_team_strength(data, "home", "attack_strength")
    away_attack, away_attack_known = _effective_team_strength(data, "away", "attack_strength")
    home_defence_weakness, home_defence_known = _effective_team_strength(data, "home", "defense_weakness")
    away_defence_weakness, away_defence_known = _effective_team_strength(data, "away", "defense_weakness")

    has_context = any((
        home_attack_known, away_attack_known,
        home_defence_known, away_defence_known,
    ))
    return {
        "source": "prematch_opponent_matchup" if has_context else "neutral_missing_context",
        "home_attack_challenge": round(max(0.70, min(1.40, 1.0 / away_defence_weakness)), 4),
        "away_attack_challenge": round(max(0.70, min(1.40, 1.0 / home_defence_weakness)), 4),
        "home_defence_challenge": round(max(0.70, min(1.40, away_attack)), 4),
        "away_defence_challenge": round(max(0.70, min(1.40, home_attack)), 4),
    }


def condition_process_evidence(
    signal: float,
    opponent_challenge: float,
    adjustment_strength: float = 0.35,
) -> Tuple[float, float]:
    """Condition a bounded residual on opponent quality, without hard thresholds.

    Positive evidence is amplified against stronger opposition and dampened
    against weaker opposition. Negative evidence behaves in the opposite
    direction: underperformance against weak opposition is more concerning.
    The returned multiplier is capped to avoid one match dominating ratings.
    """
    value = _finite_number(signal)
    challenge = _finite_number(opponent_challenge)
    strength = _finite_number(adjustment_strength)
    if value is None:
        return 0.0, 1.0
    if challenge is None or challenge <= 0.0:
        challenge = 1.0
    if strength is None:
        strength = 0.35

    challenge = max(0.70, min(1.40, challenge))
    strength = max(0.0, min(0.50, strength))
    if abs(value) < 1e-12 or abs(challenge - 1.0) < 1e-12 or strength == 0.0:
        return value, 1.0

    directional_quality = challenge if value > 0.0 else 1.0 / challenge
    factor = max(0.85, min(1.15, 1.0 + strength * (directional_quality - 1.0)))
    return value * factor, factor
