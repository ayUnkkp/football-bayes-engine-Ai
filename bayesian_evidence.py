"""Deterministic reconciliation helpers for cumulative live-match evidence."""
import math
from typing import Any, Dict, Optional, Tuple


def reconcile_cumulative_counter(current: Any, previous: Any) -> Tuple[float, Optional[float], str]:
    """Return (delta, next_baseline, status) without replaying missing/reset counters."""
    def clean(value: Any) -> Optional[float]:
        try:
            number = float(value) if value is not None else None
        except (TypeError, ValueError):
            return None
        return number if number is not None and math.isfinite(number) and number >= 0 else None

    cur, prev = clean(current), clean(previous)
    if cur is None:
        return 0.0, prev, "MISSING_PRESERVED"
    if prev is None:
        return cur, cur, "BASELINE_INITIALIZED"
    if cur < prev:
        return 0.0, cur, "COUNTER_RESET_REBASED"
    return cur - prev, cur, "UPDATED"


def reconcile_shot_sot_counters(
    delta_shots: float,
    delta_sot: float,
    previous_unpaired_sot: float = 0.0,
) -> Dict[str, float]:
    """Align independently updated cumulative shot/SOT counters without double counting."""
    net = max(0.0, float(previous_unpaired_sot or 0.0)) + max(0.0, float(delta_sot or 0.0)) - max(0.0, float(delta_shots or 0.0))
    return {
        "non_sot_shots": max(0.0, -net),
        "unpaired_sot": max(0.0, net),
    }


def reconcile_delayed_goal_sot(
    prev_meta: Dict[str, Any],
    side: str,
    delta_sot: float,
    goal_events: int,
    per_sot_xg: float,
    reliability: float,
) -> Dict[str, float]:
    """Match goals and SOT in either arrival order; retract provisional creation once."""
    suffix = str(side).lower()
    pending_sot = max(0.0, float(prev_meta.get(f"bayes_pending_creation_sot_{suffix}") or 0.0))
    pending_xg = max(0.0, float(prev_meta.get(f"bayes_pending_creation_xg_{suffix}") or 0.0))
    pending_weighted_xg = max(
        0.0, float(prev_meta.get(f"bayes_pending_creation_weighted_xg_{suffix}") or 0.0)
    )
    pending_goals = max(0, int(prev_meta.get(f"bayes_pending_goal_count_{suffix}") or 0))

    current_sot = max(0.0, float(delta_sot or 0.0))
    goals = max(0, int(goal_events or 0))

    # First pair events arriving in the same refresh.
    same_tick_matches = min(current_sot, float(goals))
    remaining_sot = current_sot - same_tick_matches
    remaining_goals = goals - int(same_tick_matches)

    # Then pair SOT arriving late for goals already seen in an earlier refresh.
    delayed_sot_matches = min(remaining_sot, float(pending_goals))
    remaining_sot -= delayed_sot_matches
    pending_goals -= int(delayed_sot_matches)

    # Finally, pair goals arriving late for SOTs provisionally counted as chances.
    reclassified = min(pending_sot, float(remaining_goals))
    fraction = reclassified / pending_sot if pending_sot > 0 else 0.0
    correction_xg = pending_xg * fraction
    correction_weighted_xg = pending_weighted_xg * fraction

    new_creation_sot = remaining_sot
    pending_sot = max(0.0, pending_sot - reclassified) + new_creation_sot
    pending_xg = max(0.0, pending_xg - correction_xg) + new_creation_sot * max(0.0, float(per_sot_xg))
    pending_weighted_xg = (
        max(0.0, pending_weighted_xg - correction_weighted_xg)
        + new_creation_sot * max(0.0, float(per_sot_xg))
        * max(0.0, min(0.65, float(reliability)))
    )
    pending_goals += int(remaining_goals - reclassified)

    return {
        "new_creation_sot": new_creation_sot,
        "reclassified_sot": reclassified,
        "same_tick_goal_sot": same_tick_matches,
        "delayed_goal_sot": delayed_sot_matches,
        "pending_sot": pending_sot,
        "pending_xg": pending_xg,
        "pending_weighted_xg": pending_weighted_xg,
        "pending_goals": pending_goals,
        "correction_xg": correction_xg,
        "correction_weighted_xg": correction_weighted_xg,
    }
