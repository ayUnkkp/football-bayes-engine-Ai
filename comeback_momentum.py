"""Explainable short-term comeback momentum features for live goal hazards."""
import math
import re
from typing import Any, Dict, Iterable, Optional


def _clock_minute(value: Any) -> Optional[float]:
    match = re.search(r"(\d+)(?:\+(\d+))?", str(value or ""))
    if not match:
        return None
    return float(match.group(1)) + float(match.group(2) or 0)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def comeback_features(
    minute: float,
    events: Iterable[Dict[str, Any]],
    stats: Dict[str, Any],
    state_h: Any,
    state_a: Any,
) -> Dict[str, float]:
    """Build bounded, non-score-duplicating momentum features from observed events.

    Current score is deliberately excluded: score-state effects remain in the
    existing hazard model. Shot/boxscore inputs are cumulative context, not
    mislabeled as a recent 10-minute window.
    """
    goal_momentum = {"HOME": 0.0, "AWAY": 0.0}
    recent_goal_counts = {"HOME": 0, "AWAY": 0}
    for event in events or []:
        if event.get("type") != "goal":
            continue
        side = str(event.get("side_key") or "").upper()
        event_minute = _clock_minute(event.get("clock"))
        if side not in goal_momentum or event_minute is None:
            continue
        age = max(0.0, float(minute) - event_minute)
        if age <= 30.0:
            goal_momentum[side] += 0.65 * math.exp(-age / 12.0)
            if age <= 12.0:
                recent_goal_counts[side] += 1

    def pressure(side: str) -> float:
        other = "a" if side == "h" else "h"
        parts = []
        # Direct attacking output dominates. Possession, passing and territory
        # are supporting context and intentionally carry much smaller weights.
        for key, weight, scale in (
            (f"sot_{side}", 0.38, 6.0),
            (f"shots_{side}", 0.27, 16.0),
            (f"corners_{side}", 0.15, 8.0),
            (f"offsides_{side}", 0.04, 4.0),
            (f"saves_{other}", 0.04, 4.0),
        ):
            raw = stats.get(key)
            if raw is None:
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(value) or value < 0.0:
                continue
            parts.append((weight, min(value / scale, 1.0)))

        for key, weight, baseline, scale in (
            (f"poss_{side}", 0.07, 50.0, 30.0),
            (f"pass_pct_{side}", 0.05, 75.0, 20.0),
        ):
            raw = stats.get(key)
            if raw is None:
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(value):
                continue
            parts.append((weight, _clamp((value - baseline) / scale, 0.0, 1.0)))

        # Cumulative provider statistics are context, not a fabricated recent
        # interval. Missing fields are excluded and remaining weights renormalized.
        total_weight = sum(weight for weight, _ in parts)
        return _clamp(
            sum(weight * value for weight, value in parts) / total_weight,
            0.0, 1.0,
        ) if total_weight > 0.0 else 0.0

    pressure_h, pressure_a = pressure("h"), pressure("a")
    vulnerability_h = _clamp(
        0.55 * goal_momentum["AWAY"] + 0.45 * pressure_a, 0.0, 1.0
    )
    vulnerability_a = _clamp(
        0.55 * goal_momentum["HOME"] + 0.45 * pressure_h, 0.0, 1.0
    )
    control_h = _clamp(
        0.40 * goal_momentum["HOME"] + 0.40 * pressure_h + 0.20 * vulnerability_a,
        0.0, 1.0,
    )
    control_a = _clamp(
        0.40 * goal_momentum["AWAY"] + 0.40 * pressure_a + 0.20 * vulnerability_h,
        0.0, 1.0,
    )
    beta = 0.25
    log_h = _clamp(beta * (control_h - control_a), math.log(0.85), math.log(1.20))
    log_a = _clamp(beta * (control_a - control_h), math.log(0.85), math.log(1.20))
    return {
        "goal_momentum_h": round(goal_momentum["HOME"], 4),
        "goal_momentum_a": round(goal_momentum["AWAY"], 4),
        "recent_goals_12m_h": float(recent_goal_counts["HOME"]),
        "recent_goals_12m_a": float(recent_goal_counts["AWAY"]),
        "pressure_h": round(pressure_h, 4),
        "pressure_a": round(pressure_a, 4),
        "defensive_vulnerability_h": round(vulnerability_h, 4),
        "defensive_vulnerability_a": round(vulnerability_a, 4),
        "momentum_multiplier_h": round(math.exp(log_h), 4),
        "momentum_multiplier_a": round(math.exp(log_a), 4),
        "momentum_model_version": "CMM-v1",
    }
