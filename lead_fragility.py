"""Lead Fragility & Momentum Shift live hazard feature."""
import math
from typing import Any, Dict


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def lead_fragility_features(
    minute: float,
    state_self: Any,
    state_opp: Any,
    momentum: Dict[str, Any],
    pressure_warning_self: float = 0.0,
    pressure_warning_opp: float = 0.0,
) -> Dict[str, Any]:
    """Adjust a side's goal hazard from a fragile opposing lead, never W/D/L directly."""
    minute = _clamp(float(minute), 0.0, 110.0)
    time_weight = _clamp((minute - 35.0) / 35.0, 0.0, 1.0)
    own_lead = str(getattr(state_self, "score_state", "EVEN")).startswith("LEADING")
    opp_lead = str(getattr(state_opp, "score_state", "EVEN")).startswith("LEADING")
    p_self = _clamp(float(pressure_warning_self or 0.0), 0.0, 1.0)
    p_opp = _clamp(float(pressure_warning_opp or 0.0), 0.0, 1.0)

    def vulnerability(state: Any, interval_pressure: float, cmm_value: float) -> float:
        return _clamp(
            0.42 * max(0.0, float(getattr(state, "d_pressure", 0.0)))
            + 0.28 * float(getattr(state, "q_quality", 0.0))
            + 0.18 * max(0.0, float(getattr(state, "spd", 0.0)) / 1.5)
            + 0.12 * interval_pressure
            + 0.20 * _clamp(cmm_value, 0.0, 1.0),
            0.0, 1.0,
        )

    v_self = vulnerability(
        state_self, p_self, float(momentum.get("defensive_vulnerability_h", 0.0) or 0.0)
    )
    v_opp = vulnerability(
        state_opp, p_opp, float(momentum.get("defensive_vulnerability_a", 0.0) or 0.0)
    )
    counter = _clamp(float(getattr(state_self, "c_counter", 0.0)), 0.0, 1.0)

    if opp_lead:
        fragility = v_opp
        margin_weight = 1.0 if getattr(state_opp, "score_state", "") == "LEADING_1" else 0.72
        multiplier = math.exp(0.22 * fragility * time_weight * margin_weight)
        status = "opponent_lead_fragile" if fragility >= 0.25 else "opponent_lead_stable"
    elif own_lead:
        fragility = v_self * (1.0 - 0.55 * counter)
        margin_weight = 1.0 if getattr(state_self, "score_state", "") == "LEADING_1" else 0.72
        multiplier = math.exp(-0.10 * fragility * time_weight * margin_weight)
        status = "own_lead_fragile" if fragility >= 0.25 else "own_lead_stable"
    else:
        fragility, multiplier, status = 0.0, 1.0, "no_lead_state"

    return {
        "status": status,
        "fragility": round(fragility, 4),
        "control_shift": round(_clamp(0.55 * (p_opp - p_self), -1.0, 1.0), 4),
        "hazard_multiplier": round(_clamp(multiplier, 0.88, 1.24), 4),
        "pressure_self": round(p_self, 4),
        "pressure_opp": round(p_opp, 4),
        "model_version": "LFMS-v1",
    }
