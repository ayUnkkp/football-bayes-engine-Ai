"""Leakage-safe evaluation of archived DFIS pre-match probability forecasts."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, Iterable, Optional

PROBABILITY_MODEL_VERSION = "DFIS-NB-env-mixture-v1"
OUTCOMES = ("H", "D", "A")


def _number(value: Any) -> Optional[float]:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _actual_outcome(feature: Dict[str, Any]) -> Optional[str]:
    explicit = str(feature.get("actual_outcome") or "").upper()
    if explicit in OUTCOMES:
        return explicit
    home, away = _number(feature.get("goals_h")), _number(feature.get("goals_a"))
    if home is None or away is None or home < 0 or away < 0:
        return None
    return "H" if home > away else ("A" if away > home else "D")


def evaluate_probability_archive(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Evaluate saved forecasts only; never reconstruct a forecast from final data."""
    excluded = {
        "wrong_model_version": 0,
        "missing_outcome": 0,
        "invalid_probabilities": 0,
    }
    evaluated = []
    scoreline_losses = []
    scoreline_top_hits = 0

    for row in rows:
        feature = row.get("feature_data") or {}
        if feature.get("prematch_probability_model_version") != PROBABILITY_MODEL_VERSION:
            excluded["wrong_model_version"] += 1
            continue
        actual = _actual_outcome(feature)
        if actual is None:
            excluded["missing_outcome"] += 1
            continue
        probs = {
            "H": _number(feature.get("prematch_prob_home")),
            "D": _number(feature.get("prematch_prob_draw")),
            "A": _number(feature.get("prematch_prob_away")),
        }
        if any(v is None or v < 0.0 or v > 1.0 for v in probs.values()):
            excluded["invalid_probabilities"] += 1
            continue
        total = sum(probs.values())
        if not 0.98 <= total <= 1.02:
            excluded["invalid_probabilities"] += 1
            continue
        # Normalize tiny storage/rounding drift only; do not calibrate forecasts here.
        probs = {k: v / total for k, v in probs.items()}
        evaluated.append((probs, actual))

        goals_h = int(_number(feature.get("goals_h")) or 0)
        goals_a = int(_number(feature.get("goals_a")) or 0)
        matrix = feature.get("prematch_score_matrix") or {}
        if 0 <= goals_h <= 7 and 0 <= goals_a <= 7 and isinstance(matrix, dict):
            exact_p = _number(matrix.get(f"{goals_h}-{goals_a}"))
            if exact_p is not None and exact_p >= 0.0:
                scoreline_losses.append(-math.log(max(exact_p, 1e-12)))
                if matrix:
                    top_key = max(matrix, key=lambda k: _number(matrix.get(k)) or -1.0)
                    scoreline_top_hits += int(top_key == f"{goals_h}-{goals_a}")

    n = len(evaluated)
    if not n:
        return {
            "evaluated_matches": 0,
            "excluded_rows": excluded,
            "brier_score": None,
            "log_loss": None,
            "scoreline_log_loss": None,
            "scoreline_samples": 0,
            "calibration": {},
            "message": "No completed archive rows contain a valid forecast from this probability model yet.",
        }

    brier_total = 0.0
    log_total = 0.0
    sums = {k: 0.0 for k in OUTCOMES}
    observed = {k: 0 for k in OUTCOMES}
    bins = {k: defaultdict(lambda: [0, 0.0, 0]) for k in OUTCOMES}
    correct = 0

    for probs, actual in evaluated:
        correct += int(max(probs, key=probs.get) == actual)
        for key in OUTCOMES:
            target = 1.0 if actual == key else 0.0
            p = probs[key]
            brier_total += (p - target) ** 2
            sums[key] += p
            observed[key] += int(target)
            bucket = min(9, int(p * 10))
            bins[key][bucket][0] += 1
            bins[key][bucket][1] += p
            bins[key][bucket][2] += int(target)
        log_total -= math.log(max(probs[actual], 1e-12))

    calibration = {}
    for key in OUTCOMES:
        calibration[key] = [
            {
                "bin": f"{bucket / 10:.1f}-{(bucket + 1) / 10:.1f}",
                "count": values[0],
                "mean_predicted": round(values[1] / values[0], 4),
                "observed_rate": round(values[2] / values[0], 4),
            }
            for bucket, values in sorted(bins[key].items()) if values[0]
        ]

    return {
        "evaluated_matches": n,
        "excluded_rows": excluded,
        "brier_score": round(brier_total / n, 6),
        "log_loss": round(log_total / n, 6),
        "accuracy": round(correct / n, 4),
        "mean_predicted_probabilities": {k: round(sums[k] / n, 4) for k in OUTCOMES},
        "observed_frequencies": {k: round(observed[k] / n, 4) for k in OUTCOMES},
        "scoreline_log_loss": round(sum(scoreline_losses) / len(scoreline_losses), 6) if scoreline_losses else None,
        "scoreline_samples": len(scoreline_losses),
        "scoreline_top_hit_rate": round(scoreline_top_hits / len(scoreline_losses), 4) if scoreline_losses else None,
        "calibration": calibration,
    }
