"""Sample-size-shrunk, side-independent recent-form adjustment for DFIS."""
import math
from typing import Any, Dict, Optional


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _sample_count(form: Dict[str, Any]) -> int:
    lines = form.get("recent_lines")
    if isinstance(lines, list) and lines:
        return min(5, len(lines))
    try:
        return min(5, max(0, int(form.get("matches_used") or 0)))
    except (TypeError, ValueError):
        return 0


def _opponent_coverage_factor(form: Dict[str, Any], count: int) -> float:
    """Shrink form when too few recent opponents have usable strength estimates.

    Older/alternate callers that do not provide coverage retain prior behaviour.
    A fully covered window is unchanged; zero coverage halves the form reliability.
    """
    if count <= 0 or form.get("opponent_strength_coverage") is None:
        return 1.0
    try:
        covered = max(0, min(count, int(form.get("opponent_strength_coverage"))))
    except (TypeError, ValueError):
        return 1.0
    coverage_ratio = covered / float(count)
    return 0.50 + 0.50 * coverage_ratio


def _form_component(form: Dict[str, Any], key: str, league_mean: float,
                    is_cup: bool) -> tuple[float, int, float, float]:
    if not form.get("has_data"):
        return 1.0, 0, 0.0, 1.0
    try:
        raw = float(form.get(key))
        if not math.isfinite(raw) or raw < 0:
            return 1.0, 0, 0.0, 1.0
    except (TypeError, ValueError):
        return 1.0, 0, 0.0, 1.0
    if is_cup:
        raw = 0.85 * raw + 0.15 * league_mean
    count = _sample_count(form)
    coverage_factor = _opponent_coverage_factor(form, count)
    reliability = (count / (count + 3.0) if count else 0.0) * coverage_factor
    return (
        _clamp(raw / max(0.5, league_mean), 0.65, 1.50),
        count,
        reliability,
        coverage_factor,
    )


def calculate_recent_form_lambdas(
    avg_home: float,
    avg_away: float,
    home_form: Optional[Dict[str, Any]] = None,
    away_form: Optional[Dict[str, Any]] = None,
    is_cup: bool = False,
) -> Dict[str, Any]:
    """Use each team's available form independently; missing data is neutral."""
    hf, af = home_form or {}, away_form or {}
    league_mean = 0.5 * (float(avg_home) + float(avg_away))
    h_atk_raw, h_n, h_rel, h_opp_cov = _form_component(hf, "avg_gf", avg_home, is_cup)
    # Recent form is target-venue weighted: a home team's goals conceded
    # are compared with the league away-goal baseline, and vice versa.
    # Comparing conceded goals with the same-side scoring baseline biases
    # defensive strength and leaks a systematic error into both lambdas.
    h_def_raw, _, h_def_rel, _ = _form_component(hf, "avg_ga", avg_away, is_cup)
    a_atk_raw, a_n, a_rel, a_opp_cov = _form_component(af, "avg_gf", avg_away, is_cup)
    a_def_raw, _, a_def_rel, _ = _form_component(af, "avg_ga", avg_home, is_cup)

    # Shrink each signal separately. A missing opponent form is exactly neutral,
    # rather than suppressing the available team's information.
    h_atk = 1.0 + h_rel * (h_atk_raw - 1.0)
    h_def = 1.0 + h_def_rel * (h_def_raw - 1.0)
    a_atk = 1.0 + a_rel * (a_atk_raw - 1.0)
    a_def = 1.0 + a_def_rel * (a_def_raw - 1.0)

    form_weight = 0.45 if is_cup else 0.55
    home_factor = _clamp(math.sqrt(h_atk * a_def), 0.78, 1.22)
    away_factor = _clamp(math.sqrt(a_atk * h_def), 0.78, 1.22)
    lambda_home = max(0.20, float(avg_home) * (1.0 + form_weight * (home_factor - 1.0)))
    lambda_away = max(0.20, float(avg_away) * (1.0 + form_weight * (away_factor - 1.0)))

    return {
        "lambda_home": lambda_home,
        "lambda_away": lambda_away,
        "home_attack_raw_factor": h_atk_raw,
        "home_defence_raw_factor": h_def_raw,
        "away_attack_raw_factor": a_atk_raw,
        "away_defence_raw_factor": a_def_raw,
        "home_attack_effective_factor": h_atk,
        "home_defence_effective_factor": h_def,
        "away_attack_effective_factor": a_atk,
        "away_defence_effective_factor": a_def,
        "home_matches_used": h_n,
        "away_matches_used": a_n,
        "home_form_reliability": round(h_rel, 4),
        "home_defence_reliability": round(h_def_rel, 4),
        "away_form_reliability": round(a_rel, 4),
        "away_defence_reliability": round(a_def_rel, 4),
        "home_opponent_coverage_factor": round(h_opp_cov, 4),
        "away_opponent_coverage_factor": round(a_opp_cov, 4),
        "form_weight": form_weight,
    }
