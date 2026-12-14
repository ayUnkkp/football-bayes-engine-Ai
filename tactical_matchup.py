"""Leakage-safe, diagnostic-only tactical matchup feature collection for DFIS.

This module deliberately does not alter production lambdas. It builds continuous
attack-vs-defence interaction features from completed matches strictly before
the target kickoff, then stores full-time residual labels for later rolling
validation. Sparse or missing histories remain explicitly unavailable.
"""
from __future__ import annotations

import math
import re
import unicodedata
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Optional, Tuple

TACTICAL_MATCHUP_VERSION = "DFIS-tactical-matchup-v1-proxy-archive"
TACTICAL_LEARNING_VERSION = "DFIS-tactical-learning-labels-v1"
MAX_HISTORY_MATCHES = 30
MAX_HISTORY_DAYS = 730.0
RECENCY_HALF_LIFE_DAYS = 240.0
MIN_PROFILE_MATCHES = 4
MIN_FEATURE_OBSERVATIONS = 3
MIN_LEAGUE_BASELINE_OBSERVATIONS = 8

# Metrics are observable box-score proxies, not claims about a team's exact
# formation or tactical identity.
_ATTACK_METRICS = {
    "shots": ("shots", 5.0),
    "sot": ("sot", 2.0),
    "proxy_xg": ("proxy_xg", 0.25),
    "corners": ("corners", 2.0),
    "possession": ("possession", 12.0),
    "pass_accuracy": ("pass_pct", 8.0),
    "offsides": ("offsides", 1.0),
}
_DEFENCE_METRICS = {
    "shots_allowed": ("shots", 5.0),
    "sot_allowed": ("sot", 2.0),
    "proxy_xg_allowed": ("proxy_xg", 0.25),
    "corners_allowed": ("corners", 2.0),
    "possession_allowed": ("possession", 12.0),
    "pass_accuracy_allowed": ("pass_accuracy", 8.0),
}
_PAIR_DIMENSIONS = (
    ("shot_volume_vs_shots_allowed", "shots", "shots_allowed"),
    ("shot_accuracy_vs_sot_allowed", "sot", "sot_allowed"),
    ("chance_quality_vs_xg_allowed", "proxy_xg", "proxy_xg_allowed"),
    ("territory_pressure_vs_corners_allowed", "corners", "corners_allowed"),
)


def _number(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _parse_date(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        current = value
    else:
        raw = str(value or "").strip()
        if not raw:
            return None
        try:
            current = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return None
    if current.tzinfo is None:
        return current.replace(tzinfo=timezone.utc)
    return current.astimezone(timezone.utc)


def _team_key(value: Any) -> str:
    normalized = unicodedata.normalize("NFKD", str(value or "").casefold())
    ascii_name = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", ascii_name).strip()


def _league_key(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").casefold()).strip()


def _side_stats(feature: Dict[str, Any], side: str) -> Dict[str, Optional[float]]:
    suffix = "h" if side == "home" else "a"
    values: Dict[str, Optional[float]] = {}
    for output, (source, _floor_std) in _ATTACK_METRICS.items():
        values[output] = _number(feature.get(f"{source}_{suffix}"))
    return values


def _match_weight(feature: Dict[str, Any], age_days: float) -> float:
    recency = math.pow(0.5, max(0.0, age_days) / RECENCY_HALF_LIFE_DAYS)
    red_events = feature.get("red_card_events")
    event_red_count = len(red_events) if isinstance(red_events, list) else 0
    stats_red_count = int((_number(feature.get("red_h")) or 0) + (_number(feature.get("red_a")) or 0))
    red_count = max(event_red_count, stats_red_count)
    red_discount = 0.60 if red_count > 0 else 1.0
    goals_h = _number(feature.get("goals_h"))
    goals_a = _number(feature.get("goals_a"))
    margin_discount = 1.0
    if goals_h is not None and goals_a is not None:
        margin_discount = max(0.60, 1.0 / (1.0 + 0.08 * abs(goals_h - goals_a)))
    return max(0.05, recency * red_discount * margin_discount)


def _mean_std(values: Iterable[float]) -> Optional[Tuple[float, float, int]]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if len(clean) < MIN_LEAGUE_BASELINE_OBSERVATIONS:
        return None
    mean = sum(clean) / len(clean)
    variance = sum((value - mean) ** 2 for value in clean) / max(1, len(clean) - 1)
    return mean, math.sqrt(max(0.0, variance)), len(clean)


def _profile_for_team(
    entries: list[Dict[str, Any]],
    baselines: Dict[str, Dict[str, Tuple[float, float, int]]],
) -> Dict[str, Any]:
    entries = sorted(entries, key=lambda item: item["date"], reverse=True)[:MAX_HISTORY_MATCHES]
    attack: Dict[str, Any] = {}
    defence: Dict[str, Any] = {}
    metrics = (
        ("attack", _ATTACK_METRICS, attack),
        ("defence", _DEFENCE_METRICS, defence),
    )
    observed_match_count = len(entries)

    for section, definitions, destination in metrics:
        for metric, (source_metric, floor_std) in definitions.items():
            weighted_raw = 0.0
            weighted_z = 0.0
            total_weight = 0.0
            observations = 0
            baseline_count = 0
            for entry in entries:
                raw = (
                    entry["attack"].get(metric)
                    if section == "attack"
                    else entry["defence"].get(metric)
                )
                if raw is None:
                    continue
                baseline_metric = metric if metric == "pass_accuracy" else source_metric
                baseline = baselines.get(entry["league"], {}).get(baseline_metric)
                if baseline is None:
                    continue
                mean, std, n_baseline = baseline
                scale = max(floor_std, std)
                z_score = max(-2.5, min(2.5, (raw - mean) / scale))
                weight = entry["weight"]
                weighted_raw += raw * weight
                weighted_z += z_score * weight
                total_weight += weight
                observations += 1
                baseline_count = max(baseline_count, n_baseline)
            if observations:
                support = min(0.75, observations / (observations + 8.0))
                coverage = min(1.0, observations / max(1, observed_match_count))
                baseline_reliability = min(1.0, baseline_count / 20.0)
                reliability = support * coverage * baseline_reliability
                destination[metric] = {
                    "raw_mean": round(weighted_raw / total_weight, 4),
                    "z_score": round(weighted_z / total_weight, 4),
                    "observations": observations,
                    "reliability": round(reliability, 4),
                }
            else:
                destination[metric] = {
                    "raw_mean": None,
                    "z_score": None,
                    "observations": 0,
                    "reliability": 0.0,
                }

    attack_ready = sum(
        1 for key in ("shots", "sot", "proxy_xg", "corners")
        if attack.get(key, {}).get("observations", 0) >= MIN_FEATURE_OBSERVATIONS
    )
    defence_ready = sum(
        1 for key in ("shots_allowed", "sot_allowed", "proxy_xg_allowed", "corners_allowed")
        if defence.get(key, {}).get("observations", 0) >= MIN_FEATURE_OBSERVATIONS
    )
    profile_reliability = sum(
        item["reliability"]
        for block in (attack, defence)
        for item in block.values()
    ) / max(1, len(attack) + len(defence))
    available = (
        observed_match_count >= MIN_PROFILE_MATCHES
        and attack_ready >= 2
        and defence_ready >= 2
        and profile_reliability >= 0.08
    )
    return {
        "available": available,
        "matches_used": observed_match_count,
        "attack_dimensions_ready": attack_ready,
        "defence_dimensions_ready": defence_ready,
        "reliability": round(profile_reliability, 4),
        "attack": attack,
        "defence": defence,
        "reason": None if available else "insufficient_team_or_metric_history",
    }


def _directional_interactions(
    attack_profile: Dict[str, Any],
    defence_profile: Dict[str, Any],
) -> Dict[str, Any]:
    components: Dict[str, Any] = {}
    usable = []
    for label, attack_key, defence_key in _PAIR_DIMENSIONS:
        attack_item = (attack_profile.get("attack") or {}).get(attack_key) or {}
        defence_item = (defence_profile.get("defence") or {}).get(defence_key) or {}
        attack_z = _number(attack_item.get("z_score"))
        defence_z = _number(defence_item.get("z_score"))
        observations = min(
            int(attack_item.get("observations") or 0),
            int(defence_item.get("observations") or 0),
        )
        reliability = min(
            _number(attack_item.get("reliability")) or 0.0,
            _number(defence_item.get("reliability")) or 0.0,
        )
        available = (
            attack_z is not None
            and defence_z is not None
            and observations >= MIN_FEATURE_OBSERVATIONS
            and reliability > 0.0
            and bool(attack_profile.get("available"))
            and bool(defence_profile.get("available"))
        )
        interaction = attack_z * defence_z if available else None
        if available:
            usable.append(interaction)
        components[label] = {
            "attack_z": round(attack_z, 4) if attack_z is not None else None,
            "opponent_defence_weakness_z": round(defence_z, 4) if defence_z is not None else None,
            "interaction_product": round(interaction, 4) if interaction is not None else None,
            "observations": observations,
            "reliability": round(reliability, 4),
            "available": available,
        }
    return {
        "available": len(usable) >= 2,
        "dimensions_available": len(usable),
        # Descriptive co-occurrence only; this is not a calibrated lambda effect.
        "co_occurrence_index": round(sum(usable) / len(usable), 4) if len(usable) >= 2 else None,
        "components": components,
    }


def build_tactical_matchup_context(
    home_team: str,
    away_team: str,
    league: str,
    target_date: Any,
    archive_rows: Iterable[Dict[str, Any]],
    target_match_id: str = "",
) -> Dict[str, Any]:
    """Build two directional matchup feature sets using only pre-kickoff archives."""
    target = _parse_date(target_date)
    empty = {
        "version": TACTICAL_MATCHUP_VERSION,
        "status": "collecting_history",
        "source": "historical_match_feature_archive",
        "as_of": target.isoformat() if target else None,
        "history_matches_considered": 0,
        "home": {"available": False, "matches_used": 0, "reason": "missing_target_or_history"},
        "away": {"available": False, "matches_used": 0, "reason": "missing_target_or_history"},
        "home_attack_vs_away_defence": {"available": False, "dimensions_available": 0, "components": {}},
        "away_attack_vs_home_defence": {"available": False, "dimensions_available": 0, "components": {}},
        "prediction_effect": {
            "applied": False, "lambda_home_delta": 0.0, "lambda_away_delta": 0.0,
            "reason": "diagnostic_collection_only",
        },
    }
    if target is None:
        empty["status"] = "unavailable"
        empty["prediction_effect"]["reason"] = "missing_target_kickoff_time"
        return empty

    home_key, away_key = _team_key(home_team), _team_key(away_team)
    if not home_key or not away_key or home_key == away_key:
        empty["status"] = "unavailable"
        empty["prediction_effect"]["reason"] = "invalid_team_pair"
        return empty

    baselines_raw: Dict[str, Dict[str, list[float]]] = {}
    team_entries: Dict[str, list[Dict[str, Any]]] = {}
    used_matches = set()
    for row in archive_rows or []:
        if not isinstance(row, dict):
            continue
        match_id = str(row.get("match_id") or "")
        if target_match_id and match_id == str(target_match_id):
            continue
        kickoff = _parse_date(row.get("match_date"))
        if kickoff is None or kickoff >= target:
            continue
        age_days = max(0.0, (target - kickoff).total_seconds() / 86400.0)
        if age_days > MAX_HISTORY_DAYS:
            continue
        feature = row.get("feature_data")
        if not isinstance(feature, dict):
            continue
        league_key = _league_key(row.get("league"))
        if not league_key:
            continue
        home_name, away_name = str(row.get("home_team") or ""), str(row.get("away_team") or "")
        historical_home_key, historical_away_key = _team_key(home_name), _team_key(away_name)
        if not historical_home_key or not historical_away_key:
            continue
        home_stats, away_stats = _side_stats(feature, "home"), _side_stats(feature, "away")
        if not any(value is not None for value in home_stats.values()) or not any(value is not None for value in away_stats.values()):
            continue
        weight = _match_weight(feature, age_days)
        for stats in (home_stats, away_stats):
            bucket = baselines_raw.setdefault(league_key, {})
            for metric, value in stats.items():
                if value is not None:
                    bucket.setdefault(metric, []).append(value)
        for own_key, own_name, own_stats, opponent_stats in (
            (historical_home_key, home_name, home_stats, away_stats),
            (historical_away_key, away_name, away_stats, home_stats),
        ):
            defence_stats = {}
            for metric in _DEFENCE_METRICS:
                source_metric = metric.removesuffix("_allowed")
                defence_stats[metric] = opponent_stats.get(source_metric)
            team_entries.setdefault(own_key, []).append({
                "date": kickoff,
                "league": league_key,
                "team_name": own_name,
                "attack": own_stats,
                "defence": defence_stats,
                "weight": weight,
            })
        used_matches.add(match_id or kickoff.isoformat())

    baselines: Dict[str, Dict[str, Tuple[float, float, int]]] = {}
    for league_key, metrics in baselines_raw.items():
        baselines[league_key] = {}
        for metric, values in metrics.items():
            summary = _mean_std(values)
            if summary:
                baselines[league_key][metric] = summary

    home_profile = _profile_for_team(team_entries.get(home_key, []), baselines)
    away_profile = _profile_for_team(team_entries.get(away_key, []), baselines)
    home_direction = _directional_interactions(home_profile, away_profile)
    away_direction = _directional_interactions(away_profile, home_profile)
    both_ready = home_direction["available"] and away_direction["available"]
    return {
        "version": TACTICAL_MATCHUP_VERSION,
        "status": "diagnostic_ready" if both_ready else "collecting_history",
        "source": "historical_match_feature_archive",
        "as_of": target.isoformat(),
        "target_competition": str(league or ""),
        "history_matches_considered": len(used_matches),
        "home": home_profile,
        "away": away_profile,
        "home_attack_vs_away_defence": home_direction,
        "away_attack_vs_home_defence": away_direction,
        "prediction_effect": {
            "applied": False,
            "lambda_home_delta": 0.0,
            "lambda_away_delta": 0.0,
            "reason": "diagnostic_collection_only_until_rolling_validation",
        },
    }


def build_tactical_matchup_learning_record(
    matchup_context: Dict[str, Any],
    goals_home: Any,
    goals_away: Any,
    lambda_home: Any,
    lambda_away: Any,
    red_card_events: Optional[list[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Attach leakage-safe full-time residual labels to the saved prematch matchup."""
    tactical = matchup_context.get("tactical_matchup") if isinstance(matchup_context, dict) else None
    tactical = tactical if isinstance(tactical, dict) else {}
    gh, ga = _number(goals_home), _number(goals_away)
    lh, la = _number(lambda_home), _number(lambda_away)
    valid = (
        gh is not None and ga is not None and lh is not None and la is not None
        and gh >= 0.0 and ga >= 0.0 and lh > 0.0 and la > 0.0
    )
    labels: Dict[str, Any] = {}
    if valid:
        scale_h = math.sqrt(lh + 0.14 * lh * lh)
        scale_a = math.sqrt(la + 0.14 * la * la)
        home_attack = (gh - lh) / scale_h
        away_attack = (ga - la) / scale_a
        labels = {
            "home_attack_residual_z": round(home_attack, 5),
            "away_attack_residual_z": round(away_attack, 5),
            "home_defence_residual_z": round(-away_attack, 5),
            "away_defence_residual_z": round(-home_attack, 5),
        }
    red_confounded = bool(red_card_events)
    home_direction = tactical.get("home_attack_vs_away_defence") or {}
    away_direction = tactical.get("away_attack_vs_home_defence") or {}
    home_attack_ready = bool(home_direction.get("available")) and valid
    away_attack_ready = bool(away_direction.get("available")) and valid
    any_ready = home_attack_ready or away_attack_ready
    if not valid:
        reason = "missing_valid_prematch_lambda_or_final_score"
    elif red_confounded:
        reason = "red_card_match_requires_separate_treatment"
    elif not any_ready:
        reason = "tactical_profiles_still_accumulating"
    else:
        reason = None
    return {
        "version": TACTICAL_LEARNING_VERSION,
        "label_source": "verified_full_time_score_vs_saved_prematch_lambda",
        "labels": labels,
        "training_eligibility": {
            "home_attack": home_attack_ready and not red_confounded,
            "away_attack": away_attack_ready and not red_confounded,
            "home_defence": bool(away_direction.get("available")) and valid and not red_confounded,
            "away_defence": bool(home_direction.get("available")) and valid and not red_confounded,
        },
        "home_attack_vs_away_defence_available": bool(home_direction.get("available")),
        "away_attack_vs_home_defence_available": bool(away_direction.get("available")),
        "red_card_confounded": red_confounded,
        "prediction_effect_applied": False,
        "reason": reason,
    }
