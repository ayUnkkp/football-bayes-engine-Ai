"""DFIS residual ML engine.

Learns only from pre-match forecasts and final goals. It never writes team ratings.
The model is deliberately small, regularized, time-validated and bounded.
"""
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

MODEL_VERSION = "DFIS-residual-ridge-v2-lineup-context"
MIN_TRAIN = 100
MIN_VALIDATION = 25
RIDGE_ALPHA = 8.0


def _num(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def feature_vector(example: Dict[str, Any]) -> List[float]:
    lh = max(0.20, _num(example.get("ml_base_lambda_h", example.get("prematch_lambda_h")), 1.45))
    la = max(0.20, _num(example.get("ml_base_lambda_a", example.get("prematch_lambda_a")), 1.15))
    ph = _num(example.get("prematch_prob_home"), 0.0)
    pd = _num(example.get("prematch_prob_draw"), 0.0)
    pa = _num(example.get("prematch_prob_away"), 0.0)
    league = str(example.get("league") or "").lower()
    is_cup = float(any(x in league for x in ("cup", "copa", "coppa", "pokal", "杯")))
    is_europe = float(any(x in league for x in ("uefa", "champions", "europa", "欧冠", "欧联")))
    matchup = example.get("opponent_matchup") if isinstance(example.get("opponent_matchup"), dict) else {}
    pc = matchup.get("pre_match_context") if isinstance(matchup.get("pre_match_context"), dict) else {}
    hl = pc.get("home_lineup_context") if isinstance(pc.get("home_lineup_context"), dict) else {}
    al = pc.get("away_lineup_context") if isinstance(pc.get("away_lineup_context"), dict) else {}
    hs = pc.get("home_schedule") if isinstance(pc.get("home_schedule"), dict) else {}
    aws = pc.get("away_schedule") if isinstance(pc.get("away_schedule"), dict) else {}
    def idx(side: Dict[str, Any], key: str) -> float:
        own = side.get("own_lineup") if isinstance(side.get("own_lineup"), dict) else {}
        return _num(own.get(key), 1.0) - 1.0
    def sched(side: Dict[str, Any], key: str, scale: float) -> float:
        if not side.get("available") or side.get(key) is None:
            return 0.0
        return max(-1.0, min(1.0, _num(side.get(key), 0.0) / scale))
    context_features = [
        idx(hl, "attack_index"), idx(hl, "creation_index"), idx(hl, "finishing_index"),
        idx(hl, "defense_index"), idx(hl, "bench_attack_index"), idx(hl, "bench_defense_index"),
        idx(al, "attack_index"), idx(al, "creation_index"), idx(al, "finishing_index"),
        idx(al, "defense_index"), idx(al, "bench_attack_index"), idx(al, "bench_defense_index"),
        sched(hs, "rest_days", 7.0), sched(aws, "rest_days", 7.0),
        sched(hs, "matches_last_7d", 5.0), sched(aws, "matches_last_7d", 5.0),
        (_num(pc.get("home_attack_style", {}).get("index"), 1.0) - 1.0) if isinstance(pc.get("home_attack_style"), dict) else 0.0,
        (_num(pc.get("away_attack_style", {}).get("index"), 1.0) - 1.0) if isinstance(pc.get("away_attack_style"), dict) else 0.0,
    ]
    return [1.0, math.log(lh), math.log(la), is_cup, is_europe] + context_features


def _targets(example: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    raw_lh = example.get("ml_base_lambda_h", example.get("prematch_lambda_h"))
    raw_la = example.get("ml_base_lambda_a", example.get("prematch_lambda_a"))
    gh = example.get("goals_h")
    ga = example.get("goals_a")
    if raw_lh is None or raw_la is None or gh is None or ga is None:
        return None
    if _num(raw_lh, -1) <= 0 or _num(raw_la, -1) <= 0 or _num(gh, -1) < 0 or _num(ga, -1) < 0:
        return None
    lh = max(0.20, _num(raw_lh))
    la = max(0.20, _num(raw_la))
    # Standardized residuals prevent high-scoring leagues dominating the fit.
    return ((_num(gh) - lh) / math.sqrt(lh + 0.14 * lh * lh),
            (_num(ga) - la) / math.sqrt(la + 0.14 * la * la))


def train_residual_model(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    usable = []
    for row in rows:
        f = row.get("feature_data") if isinstance(row.get("feature_data"), dict) else {}
        ex = dict(f)
        ex["league"] = row.get("league")
        ex["match_date"] = row.get("match_date")
        target = _targets(ex)
        if target is not None:
            usable.append((str(row.get("match_date") or ""), feature_vector(ex), target))
    usable.sort(key=lambda x: x[0])
    n = len(usable)
    empty = {"enabled": False, "version": MODEL_VERSION, "sample_count": n,
             "validation_count": 0, "reason": "insufficient_samples"}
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

    penalty = np.eye(x_train.shape[1]) * RIDGE_ALPHA
    penalty[0, 0] = 0.0
    try:
        beta_h = np.linalg.solve(x_train.T @ x_train + penalty, x_train.T @ y_train[:, 0])
        beta_a = np.linalg.solve(x_train.T @ x_train + penalty, x_train.T @ y_train[:, 1])
    except np.linalg.LinAlgError:
        return {**empty, "reason": "ridge_solver_failed"}

    pred_h = x_valid @ beta_h
    pred_a = x_valid @ beta_a
    base_mse = float(np.mean(y_valid ** 2))
    model_mse = float(np.mean((y_valid - np.column_stack((pred_h, pred_a))) ** 2))
    improvement = (base_mse - model_mse) / max(1e-9, base_mse)
    if not math.isfinite(improvement) or improvement <= 0.01:
        return {**empty, "validation_count": len(valid), "reason": "no_out_of_sample_gain",
                "baseline_mse": round(base_mse, 5), "model_mse": round(model_mse, 5),
                "improvement": round(improvement, 5)}

    # Validation passed: refit on all eligible samples for the next forecast.
    x_all = np.asarray([r[1] for r in usable], dtype=float)
    y_all = np.asarray([r[2] for r in usable], dtype=float)
    full_penalty = np.eye(x_all.shape[1]) * RIDGE_ALPHA
    full_penalty[0, 0] = 0.0
    try:
        full_h = np.linalg.solve(x_all.T @ x_all + full_penalty, x_all.T @ y_all[:, 0])
        full_a = np.linalg.solve(x_all.T @ x_all + full_penalty, x_all.T @ y_all[:, 1])
    except np.linalg.LinAlgError:
        return {**empty, "reason": "full_fit_failed"}

    return {
        "enabled": True, "version": MODEL_VERSION, "sample_count": n,
        "validation_count": len(valid), "features": ["intercept", "log_lambda_h", "log_lambda_a", "cup", "europe"],
        "beta_h": [float(x) for x in full_h], "beta_a": [float(x) for x in full_a],
        "validation_baseline_mse": round(base_mse, 6),
        "validation_model_mse": round(model_mse, 6),
        "validation_improvement": round(improvement, 6),
        "trained_through": usable[-1][0],
    }


def apply_residual_model(model: Optional[Dict[str, Any]], lam_h: float, lam_a: float,
                         league: str = "", context: Optional[Dict[str, Any]] = None) -> Tuple[float, float, Dict[str, Any]]:
    if not model or not model.get("enabled"):
        return lam_h, lam_a, {"applied": False, "reason": (model or {}).get("reason", "not_trained")}
    x = np.asarray(feature_vector({
        "prematch_lambda_h": lam_h, "prematch_lambda_a": lam_a,
        "league": league,
        "opponent_matchup": context or {},
    }), dtype=float)
    bh = np.asarray(model.get("beta_h") or [], dtype=float)
    ba = np.asarray(model.get("beta_a") or [], dtype=float)
    if len(bh) != len(x) or len(ba) != len(x):
        return lam_h, lam_a, {"applied": False, "reason": "model_schema_mismatch"}
    reliability = min(0.35, max(0.0, (int(model.get("sample_count") or 0) - 100) / 500.0))
    zh = float(np.clip(x @ bh, -0.75, 0.75)) * reliability
    za = float(np.clip(x @ ba, -0.75, 0.75)) * reliability
    var_h = lam_h + 0.14 * lam_h * lam_h
    var_a = lam_a + 0.14 * lam_a * lam_a
    delta_h = float(np.clip(zh * math.sqrt(var_h), -0.12 * lam_h, 0.12 * lam_h))
    delta_a = float(np.clip(za * math.sqrt(var_a), -0.12 * lam_a, 0.12 * lam_a))
    return (max(0.25, lam_h + delta_h), max(0.20, lam_a + delta_a),
            {"applied": True, "version": model.get("version"), "sample_count": model.get("sample_count"),
             "validation_improvement": model.get("validation_improvement"),
             "reliability": round(reliability, 4), "delta_h": round(delta_h, 4),
             "delta_a": round(delta_a, 4)})
