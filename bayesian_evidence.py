"""Small, deterministic helpers for correcting delayed live-match evidence.

A shot-on-target counter can arrive before the corresponding goal event. Until the
goal is known, that SOT is temporarily treated as creation evidence. When the goal
arrives later, this module removes the exact proxy-xG contribution that was stored
for that unresolved SOT. All state is persisted in the next prediction snapshot.
"""
from typing import Any, Dict


def reconcile_delayed_goal_sot(
    prev_meta: Dict[str, Any],
    side: str,
    delta_sot: float,
    goal_events: int,
    per_sot_xg: float,
    reliability: float,
) -> Dict[str, float]:
    """Return new creation SOTs, one-time corrections, and unresolved SOT state."""
    suffix = str(side).lower()
    pending_sot = max(0.0, float(prev_meta.get(f"bayes_pending_creation_sot_{suffix}") or 0.0))
    pending_xg = max(0.0, float(prev_meta.get(f"bayes_pending_creation_xg_{suffix}") or 0.0))
    pending_weighted_xg = max(
        0.0, float(prev_meta.get(f"bayes_pending_creation_weighted_xg_{suffix}") or 0.0)
    )

    current_sot = max(0.0, float(delta_sot or 0.0))
    goals = max(0, int(goal_events or 0))
    current_goal_sot = min(current_sot, float(goals))
    new_creation_sot = current_sot - current_goal_sot

    # Only goals in excess of this refresh's SOT delta can be delayed events
    # reclassifying SOTs that were already stored in an earlier snapshot.
    late_goals = max(0.0, float(goals) - current_goal_sot)
    reclassified = min(pending_sot, late_goals)
    fraction = (reclassified / pending_sot) if pending_sot > 0.0 else 0.0
    correction_xg = pending_xg * fraction
    correction_weighted_xg = pending_weighted_xg * fraction

    pending_sot = max(0.0, pending_sot - reclassified) + new_creation_sot
    pending_xg = max(0.0, pending_xg - correction_xg) + new_creation_sot * max(0.0, float(per_sot_xg))
    pending_weighted_xg = (
        max(0.0, pending_weighted_xg - correction_weighted_xg)
        + new_creation_sot * max(0.0, float(per_sot_xg)) * max(0.0, min(0.65, float(reliability)))
    )

    return {
        "new_creation_sot": new_creation_sot,
        "reclassified_sot": reclassified,
        "correction_xg": correction_xg,
        "correction_weighted_xg": correction_weighted_xg,
        "pending_sot": pending_sot,
        "pending_xg": pending_xg,
        "pending_weighted_xg": pending_weighted_xg,
    }
