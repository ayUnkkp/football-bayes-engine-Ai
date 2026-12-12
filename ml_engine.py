"""DFIS residual ML engine.

Only pre-kickoff information is used as model input. Full-time goals are labels,
not features. The feature schema is shared by training and inference and carries
explicit availability flags so missing data is not confused with a real zero.
"""
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

MODEL_VERSION = "DFIS-residual-ridge-v3-unified-prematch"
FEATURE_PIPELINE_VERSION = "DFIS-feature-pipeline-v3"
MIN_TRAIN = 100
MIN_VALIDATION = 25
RIDGE_ALPHA = 10.0
MAX_RESIDUAL_Z = 0.65
MAX_LAMBDA_CHANGE = 0.10


def _num(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _get_path(data: Dict[str, Any], *path: str) -> Any:
    cur: Any = data
    for key in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def _value_and_missing(value: Any, scale: float = 1.0,
                       low: float = -3.0, high: float = 3.0) -> List[float]:
    """Return scaled value + missing flag; preserve observed zero as non-missing."""
    if value is None or isinstance(value, bool):
        return [0.0, 1.0]
    try:
        v = float(value)
        if not math.isfinite(v):
            return [0.0, 1.0]
        return [max(low, min(high, v / scale)), 0.0]
    except (TypeError, ValueError):
        return [0.0, 1.0]


def _lineup_value(side: Dict[str, Any], key: str) -> Any:
    own = _dict(side.get("own_lineup"))
    return own.get(key, side.get(key))


def _feature_schema(example: Dict[str, Any]) -> Tuple[List[float], List[str]]:
    """One deterministic, pre-kickoff-only feature contract for train and inference.

    Outcome, final score, live events and full-time box-score fields are deliberately
    excluded. Missing inputs have explicit flags; an observed zero remains observed.
    """
    league = str(example.get("league") or "").lower()
    is_cup = float(any(x in league for x in ("cup", "copa", "coppa", "pokal", "杯")))
    is_europe = float(any(x in league for x in ("uefa", "champions", "europa", "欧冠", "欧联")))
    matchup = _dict(example.get("opponent_matchup"))
    pc = _dict(matchup.get("pre_match_context"))

    names: List[str] = ["intercept", "log_lambda_home", "log_lambda_away", "is_cup", "is_europe"]
    values: List[float] = [
        1.0,
        math.log(max(0.20, _num(example.get("ml_base_lambda_h", example.get("prematch_lambda_h")), 1.45))),
        math.log(max(0.20, _num(example.get("ml_base_lambda_a", example.get("prematch_lambda_a")), 1.15))),
        is_cup, is_europe,
    ]

    def add(key: str, raw: Any, scale: float = 1.0,
            low: float = -3.0, high: float = 3.0) -> None:
        pair = _value_and_missing(raw, scale=scale, low=low, high=high)
        names.extend([key, f"{key}_missing"])
        values.extend(pair)

    # Team strength, role-specific lineup quality, bench depth and rotation.
    lineup_keys = (
        ("strength_index", 0.15), ("delta_from_baseline", 0.15),
        ("attack_index", 0.15), ("creation_index", 0.15),
        ("finishing_index", 0.15), ("defense_index", 0.15),
        ("progression_index", 0.15), ("bench_strength_index", 0.15),
        ("bench_attack_index", 0.15), ("bench_defense_index", 0.15),
        ("avg_fitness", 0.15), ("starter_count", 11.0),
        ("bench_count", 9.0), ("rotation_count", 5.0),
        ("key_starters_in_count", 8.0),
    )
    for side_name in ("home", "away"):
        side = _dict(pc.get(f"{side_name}_lineup_context"))
        for key, scale in lineup_keys:
            raw = _lineup_value(side, key)
            if key.endswith("_index") or key in ("avg_fitness", "strength_index"):
                raw = None if raw is None else _num(raw) - 1.0
            add(f"{side_name}_{key}", raw, scale)
        add(f"{side_name}_lineup_available", float(bool(side.get("available"))), 1.0, 0.0, 1.0)
        add(f"{side_name}_lineup_confidence_observed",
            1.0 if str(side.get("confidence") or "").lower() == "observed" else None, 1.0, 0.0, 1.0)

    # Rest, congestion and fatigue: only use values when the source says available.
    for side_name in ("home", "away"):
        schedule = _dict(pc.get(f"{side_name}_schedule"))
        available = bool(schedule.get("available"))
        add(f"{side_name}_rest_days", schedule.get("rest_days") if available else None, 7.0, -2.0, 2.0)
        add(f"{side_name}_matches_last_7d", schedule.get("matches_last_7d") if available else None, 5.0, 0.0, 2.0)
        add(f"{side_name}_fatigue_factor", pc.get(f"{side_name}_fatigue_factor"), 0.10, -1.0, 1.0)

    # Team attack style and sample reliability.
    for side_name in ("home", "away"):
        style = _dict(pc.get(f"{side_name}_attack_style"))
        add(f"{side_name}_attack_style_index",
            _num(style.get("index")) - 1.0 if style.get("available") and style.get("index") is not None else None,
            0.20)
        add(f"{side_name}_attack_style_reliability", style.get("reliability"), 1.0, 0.0, 1.0)
        add(f"{side_name}_attack_style_matches", style.get("matches"), 20.0, 0.0, 3.0)

    # Injury/availability summaries are accepted only from explicit prematch context.
    injury = _dict(pc.get("injury_context"))
    for side_name in ("home", "away"):
        item = _dict(injury.get(side_name))
        add(f"{side_name}_injury_count", item.get("count"), 5.0, 0.0, 3.0)
        add(f"{side_name}_key_absence_count", item.get("key_absence_count"), 3.0, 0.0, 3.0)
        add(f"{side_name}_injury_reliability", item.get("reliability"), 1.0, 0.0, 1.0)

    # Opponent-adjusted team ratings, recent attack/defence form and reliability.
    scalar_fields = (
        ("home_attack_strength_raw", 0.25), ("home_defense_weakness_raw", 0.25),
        ("away_attack_strength_raw", 0.25), ("away_defense_weakness_raw", 0.25),
        ("home_attack_effective", 0.25), ("home_defense_weakness_effective", 0.25),
        ("away_attack_effective", 0.25), ("away_defense_weakness_effective", 0.25),
        ("home_recent_attack_factor", 0.20), ("home_recent_defence_factor", 0.20),
        ("away_recent_attack_factor", 0.20), ("away_recent_defence_factor", 0.20),
        ("home_attack_reliability", 1.0), ("home_defense_reliability", 1.0),
        ("away_attack_reliability", 1.0), ("away_defense_reliability", 1.0),
        ("home_recent_form_reliability", 1.0), ("home_recent_defence_reliability", 1.0),
        ("away_recent_form_reliability", 1.0), ("away_recent_defence_reliability", 1.0),
        ("home_lambda_adjustment_factor", 0.20), ("away_lambda_adjustment_factor", 0.20),
        ("home_matchup_factor", 0.20), ("away_matchup_factor", 0.20),
        ("head_to_head_home_signal", 1.0), ("head_to_head_away_signal", 1.0),
        ("head_to_head_reliability", 1.0), ("head_to_head_matches_used", 10.0),
        ("home_matches_learned", 20.0), ("away_matches_learned", 20.0),
        ("matchup_rating_weight", 1.0),
        ("league_avg_home_goals", 2.0), ("league_avg_away_goals", 2.0),
    )
    for key, scale in scalar_fields:
        add(key, matchup.get(key), scale)
    for side_name in ("home", "away"):
        add(f"{side_name}_context_factor", pc.get(f"{side_name}_context_factor"), 0.20)
        add(f"{side_name}_lineup_factor", pc.get(f"{side_name}_lineup_factor"), 0.20)

    importance = _dict(pc.get("match_importance"))
    imp_value = importance.get("index", importance.get("importance"))
    add("match_importance", imp_value if importance.get("available") else None, 1.0, 0.0, 2.0)

    # Provider availability/provenance is itself useful for uncertainty control.
    for key in ("home_schedule", "away_schedule", "home_lineup_context",
                "away_lineup_context", "home_attack_style", "away_attack_style",
                "match_importance", "injury_context"):
        item = _dict(pc.get(key))
        available = item.get("available")
        add(f"availability_{key}", float(bool(available)) if available is not None else None,
            1.0, 0.0, 1.0)

    return values, names


def feature_vector(example: Dict[str, Any]) -> List[float]:
    return _feature_schema(example)[0]


def _targets(example: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    raw_lh = example.get("ml_base_lambda_h", example.get("prematch_lambda_h"))
    raw_la = example.get("ml_base_lambda_a", example.get("prematch_lambda_a"))
    gh, ga = example.get("goals_h"), example.get("goals_a")
    if raw_lh is None or raw_la is None or gh is None or ga is None:
        return None
    if _num(raw_lh, -1) <= 0 or _num(raw_la, -1) <= 0 or _num(gh, -1) < 0 or _num(ga, -1) < 0:
        return None
    lh, la = max(0.20, _num(raw_lh)), max(0.20, _num(raw_la))
    return ((_num(gh) - lh) / math.sqrt(lh + 0.14 * lh * lh),
            (_num(ga) - la) / math.sqrt(la + 0.14 * la * la))


def train_residual_model(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    usable = []
    schema_names: Optional[List[str]] = None
    for row in rows:
        f = _dict(row.get("feature_data"))
        ex = dict(f)
        ex["league"] = row.get("league")
        target = _targets(ex)
        if target is None:
            continue
        vector, names = _feature_schema(ex)
        if schema_names is None:
            schema_names = names
        if names != schema_names:
            continue
        usable.append((str(row.get("match_date") or ""), vector, target))
    usable.sort(key=lambda x: x[0])
    n = len(usable)
    empty = {
        "enabled": False, "version": MODEL_VERSION,
        "feature_pipeline_version": FEATURE_PIPELINE_VERSION,
        "sample_count": n, "validation_count": 0,
        "reason": "insufficient_samples",
    }
    if n < MIN_TRAIN + MIN_VALIDATION:
        return empty

    split = max(MIN_TRAIN, int(n * 0.80))
    train, valid = usable[:split], usable[split:]
    if len(valid) < MIN_VALIDATION:
        return empty

    x_train = np.asarray([r[1] for r in train], dtype=float)
    y_train = np.asarray([r[2] for r in train], dtype=float)
    x_valid = np.asarray([r[1] for r in valid], dtype=float)
    y_valid = np.asarray([r[2] for r in valid], dtype=float)

    def fit(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        penalty = np.eye(x.shape[1]) * RIDGE_ALPHA
        penalty[0, 0] = 0.0
        return (
            np.linalg.solve(x.T @ x + penalty, x.T @ y[:, 0]),
            np.linalg.solve(x.T @ x + penalty, x.T @ y[:, 1]),
        )

    try:
        beta_h, beta_a = fit(x_train, y_train)
    except np.linalg.LinAlgError:
        return {**empty, "reason": "ridge_solver_failed"}

    pred = np.column_stack((x_valid @ beta_h, x_valid @ beta_a))
    base_mse = float(np.mean(y_valid ** 2))
    model_mse = float(np.mean((y_valid - pred) ** 2))
    improvement = (base_mse - model_mse) / max(1e-9, base_mse)
    if not math.isfinite(improvement) or improvement <= 0.01:
        return {**empty, "validation_count": len(valid), "reason": "no_out_of_sample_gain",
                "baseline_mse": round(base_mse, 6), "model_mse": round(model_mse, 6),
                "improvement": round(improvement, 6)}

    try:
        full_h, full_a = fit(
            np.asarray([r[1] for r in usable], dtype=float),
            np.asarray([r[2] for r in usable], dtype=float),
        )
    except np.linalg.LinAlgError:
        return {**empty, "reason": "full_fit_failed"}

    return {
        "enabled": True, "version": MODEL_VERSION,
        "feature_pipeline_version": FEATURE_PIPELINE_VERSION,
        "sample_count": n, "validation_count": len(valid),
        "features": schema_names or [],
        "beta_h": [float(x) for x in full_h],
        "beta_a": [float(x) for x in full_a],
        "validation_baseline_mse": round(base_mse, 6),
        "validation_model_mse": round(model_mse, 6),
        "validation_improvement": round(improvement, 6),
        "trained_through": usable[-1][0],
    }


def apply_residual_model(model: Optional[Dict[str, Any]], lam_h: float, lam_a: float,
                         league: str = "", context: Optional[Dict[str, Any]] = None
                         ) -> Tuple[float, float, Dict[str, Any]]:
    if not model or not model.get("enabled"):
        return lam_h, lam_a, {"applied": False, "reason": (model or {}).get("reason", "not_trained")}
    ex = {
        "ml_base_lambda_h": lam_h, "ml_base_lambda_a": lam_a,
        "league": league, "opponent_matchup": _dict(context),
    }
    vector, names = _feature_schema(ex)
    x = np.asarray(vector, dtype=float)
    bh = np.asarray(model.get("beta_h") or [], dtype=float)
    ba = np.asarray(model.get("beta_a") or [], dtype=float)
    if (model.get("version") != MODEL_VERSION
            or model.get("feature_pipeline_version") != FEATURE_PIPELINE_VERSION
            or len(bh) != len(x) or len(ba) != len(x)
            or (model.get("features") and model.get("features") != names)):
        return lam_h, lam_a, {"applied": False, "reason": "model_schema_mismatch",
                              "feature_count": len(x)}
    sample_count = int(model.get("sample_count") or 0)
    reliability = min(0.30, max(0.0, (sample_count - MIN_TRAIN) / 600.0))
    zh = float(np.clip(x @ bh, -MAX_RESIDUAL_Z, MAX_RESIDUAL_Z)) * reliability
    za = float(np.clip(x @ ba, -MAX_RESIDUAL_Z, MAX_RESIDUAL_Z)) * reliability
    var_h = lam_h + 0.14 * lam_h * lam_h
    var_a = lam_a + 0.14 * lam_a * lam_a
    delta_h = float(np.clip(zh * math.sqrt(var_h), -MAX_LAMBDA_CHANGE * lam_h, MAX_LAMBDA_CHANGE * lam_h))
    delta_a = float(np.clip(za * math.sqrt(var_a), -MAX_LAMBDA_CHANGE * lam_a, MAX_LAMBDA_CHANGE * lam_a))
    return (
        max(0.25, lam_h + delta_h), max(0.20, lam_a + delta_a),
        {"applied": True, "version": model.get("version"),
         "feature_pipeline_version": FEATURE_PIPELINE_VERSION,
         "sample_count": sample_count,
         "validation_improvement": model.get("validation_improvement"),
         "reliability": round(reliability, 4),
         "feature_count": len(x),
         "delta_h": round(delta_h, 4), "delta_a": round(delta_a, 4)},
    )
