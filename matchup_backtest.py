"""Prospective diagnostics for the DFIS opponent-matchup lambda overlay.

Only evaluates archived pre-match values that were recorded before kickoff.
It never updates ratings, weights, or the live prediction model.
"""
import math
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

ARCHIVE_VERSION = "DFIS-feature-archive-v3-conservative-matchup"


def _number(value: Any) -> Optional[float]:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _metrics(observations: List[Tuple[float, float]]) -> Dict[str, Any]:
    if not observations:
        return {"count": 0, "mae": None, "rmse": None, "bias_pred_minus_actual": None,
                "poisson_mean_nll_diagnostic": None}
    errors = [pred - actual for pred, actual in observations]
    mae = sum(abs(e) for e in errors) / len(errors)
    rmse = math.sqrt(sum(e * e for e in errors) / len(errors))
    bias = sum(errors) / len(errors)
    nll = sum(
        max(0.01, pred) - actual * math.log(max(0.01, pred)) + math.lgamma(actual + 1.0)
        for pred, actual in observations
    ) / len(observations)
    return {
        "count": len(observations),
        "mae": round(mae, 5),
        "rmse": round(rmse, 5),
        "bias_pred_minus_actual": round(bias, 5),
        "poisson_mean_nll_diagnostic": round(nll, 5),
    }


def _improvement(before: Optional[float], after: Optional[float]) -> Optional[float]:
    if before is None or after is None or abs(before) < 1e-12:
        return None
    return round((before - after) / abs(before) * 100.0, 3)


def evaluate_opponent_matchup_rows(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Compare baseline lambda with the saved pre-ML matchup lambda on identical matches."""
    baseline: List[Tuple[float, float]] = []
    adjusted: List[Tuple[float, float]] = []
    by_league: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)
    dates: List[str] = []
    used_match_ids = set()
    excluded = {"wrong_archive_version": 0, "missing_matchup_context": 0, "invalid_values": 0}

    for row in rows:
        feature = row.get("feature_data") if isinstance(row.get("feature_data"), dict) else {}
        if feature.get("model_version") != ARCHIVE_VERSION:
            excluded["wrong_archive_version"] += 1
            continue
        ctx = feature.get("opponent_matchup") if isinstance(feature.get("opponent_matchup"), dict) else {}
        if not ctx:
            excluded["missing_matchup_context"] += 1
            continue

        values = (
            _number(ctx.get("baseline_lambda_home")),
            _number(ctx.get("baseline_lambda_away")),
            _number(ctx.get("matchup_lambda_home_before_ml")),
            _number(ctx.get("matchup_lambda_away_before_ml")),
            _number(feature.get("goals_h")),
            _number(feature.get("goals_a")),
        )
        if any(v is None for v in values):
            excluded["invalid_values"] += 1
            continue
        base_h, base_a, adj_h, adj_a, goals_h, goals_a = values
        if min(base_h, base_a, adj_h, adj_a) <= 0 or min(goals_h, goals_a) < 0:
            excluded["invalid_values"] += 1
            continue

        baseline.extend(((base_h, goals_h), (base_a, goals_a)))
        adjusted.extend(((adj_h, goals_h), (adj_a, goals_a)))
        league = str(row.get("league") or "UNKNOWN")
        by_league[league].extend(((base_h, adj_h, goals_h), (base_a, adj_a, goals_a)))
        used_match_ids.add(str(row.get("match_id") or ""))
        if row.get("match_date"):
            dates.append(str(row["match_date"]))

    base_metrics = _metrics(baseline)
    adjusted_metrics = _metrics(adjusted)
    mae_gain = _improvement(base_metrics.get("mae"), adjusted_metrics.get("mae"))
    nll_gain = _improvement(
        base_metrics.get("poisson_mean_nll_diagnostic"),
        adjusted_metrics.get("poisson_mean_nll_diagnostic"),
    )

    league_summary = {}
    for league, values in sorted(by_league.items()):
        b = _metrics([(x[0], x[2]) for x in values])
        a = _metrics([(x[1], x[2]) for x in values])
        league_summary[league] = {
            "matches": len(values) // 2,
            "baseline": b,
            "matchup_adjusted": a,
            "mae_improvement_pct": _improvement(b.get("mae"), a.get("mae")),
        }

    sample_matches = len(used_match_ids)
    if sample_matches < 30:
        verdict = "insufficient_sample"
    elif mae_gain is not None and mae_gain > 0 and nll_gain is not None and nll_gain > 0:
        verdict = "promising_not_yet_proven"
    elif mae_gain is not None and mae_gain < 0 and nll_gain is not None and nll_gain < 0:
        verdict = "matchup_overlay_hurts_on_this_sample"
    else:
        verdict = "mixed_or_inconclusive"

    return {
        "status": "ok",
        "archive_version_required": ARCHIVE_VERSION,
        "evaluated_matches": sample_matches,
        "side_observations": len(baseline),
        "date_from": min(dates) if dates else None,
        "date_to": max(dates) if dates else None,
        "baseline": base_metrics,
        "matchup_adjusted_pre_ml": adjusted_metrics,
        "mae_improvement_pct": mae_gain,
        "poisson_mean_nll_improvement_pct": nll_gain,
        "verdict": verdict,
        "by_league": league_summary,
        "excluded_rows": excluded,
        "interpretation": (
            "This is a retrospective diagnostic on archived pre-kickoff lambdas, not a fully "
            "reconstructed rolling-origin backtest. The Poisson NLL is a mean-only diagnostic; "
            "the production score distribution is Negative Binomial. No model parameters are changed."
        ),
    }
