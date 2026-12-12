"""Conservative pre-match context modifiers using already stored DFIS data."""
import math
from datetime import datetime, timezone
from typing import Any, Dict, Optional


def _number(value: Any) -> Optional[float]:
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _date(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        d = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return d.replace(tzinfo=timezone.utc) if d.tzinfo is None else d.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def team_schedule_context(team: str, target_match_id: str, target_date: Any,
                          matches: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    target = _date(target_date)
    if not team or target is None:
        return {"available": False, "rest_days": None, "matches_last_7d": None}
    name = team.strip().casefold()
    previous = []
    for mid, row in (matches or {}).items():
        if str(mid) == str(target_match_id) or str(row.get("status") or "").upper() != "FINISHED":
            continue
        if row.get("home_score") is None or row.get("away_score") is None:
            continue
        if name not in (str(row.get("home_team") or "").strip().casefold(),
                        str(row.get("away_team") or "").strip().casefold()):
            continue
        d = _date(row.get("match_date"))
        if d and d < target:
            previous.append(d)
    if not previous:
        return {"available": False, "rest_days": None, "matches_last_7d": None}
    previous.sort(reverse=True)
    rest = max(0.0, (target - previous[0]).total_seconds() / 86400.0)
    count = sum(1 for d in previous if (target - d).total_seconds() <= 7 * 86400)
    return {"available": True, "rest_days": round(rest, 2), "matches_last_7d": count}


def _profile_style_index(profile: Dict[str, Any], league_profiles: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    n, m = int(profile.get("accuracy_n") or 0), int(profile.get("matches") or 0)
    if m < 8 or n < 8:
        return {"available": False, "index": 1.0, "reliability": 0.0}
    ratios = []
    for key, weight in (("avg_shots", 0.425), ("avg_sot", 0.425), ("avg_possession", 0.15)):
        value = _number(profile.get(key))
        peers = [_number(p.get(key)) for p in (league_profiles or {}).values()
                 if int(p.get("matches") or 0) >= 8 and _number(p.get(key)) is not None
                 and _number(p.get(key)) > 0]
        if value is not None and value > 0 and len(peers) >= 4:
            baseline = sum(peers) / len(peers)
            ratios.append((max(0.75, min(1.25, value / baseline)), weight))
    if not ratios:
        return {"available": False, "index": 1.0, "reliability": 0.0}
    total = sum(w for _, w in ratios)
    raw = math.exp(sum(math.log(r) * w for r, w in ratios) / total)
    reliability = min(0.65, n / (n + 20.0))
    return {"available": True, "index": max(0.965, min(1.035, 1 + reliability * (raw - 1))),
            "reliability": round(reliability, 4), "matches": m, "accuracy_n": n}


def _fatigue_factor(schedule: Dict[str, Any]) -> float:
    if not schedule.get("available"):
        return 1.0
    rest = _number(schedule.get("rest_days"))
    count = int(schedule.get("matches_last_7d") or 0)
    if rest is None:
        return 1.0
    penalty = 0.035 if rest < 2.5 else (0.020 if rest < 3.5 else 0.0)
    if count >= 3:
        penalty += 0.020
    return max(0.94, 1.0 - penalty)


def apply_pre_match_context(lambda_home: float, lambda_away: float,
                            home_profile: Optional[Dict[str, Any]] = None,
                            away_profile: Optional[Dict[str, Any]] = None,
                            all_profiles: Optional[Dict[str, Dict[str, Any]]] = None,
                            home_schedule: Optional[Dict[str, Any]] = None,
                            away_schedule: Optional[Dict[str, Any]] = None,
                            home_lineup: Optional[Dict[str, Any]] = None,
                            away_lineup: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    profiles = all_profiles or {}
    hs = _profile_style_index(home_profile or {}, profiles)
    aws = _profile_style_index(away_profile or {}, profiles)
    hf, af = _fatigue_factor(home_schedule or {}), _fatigue_factor(away_schedule or {})
    def lineup_factor(own: Optional[Dict[str, Any]], opp: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        own, opp = own or {}, opp or {}
        own_n, opp_n = int(own.get("starter_count") or 0), int(opp.get("starter_count") or 0)
        own_ok = own_n >= 10 and own.get("confidence") not in ("missing", "low_confidence")
        opp_ok = opp_n >= 10 and opp.get("confidence") not in ("missing", "low_confidence")
        own_attack = _number(own.get("attack_index")) if own_ok else None
        own_creation = _number(own.get("creation_index")) if own_ok else None
        own_finishing = _number(own.get("finishing_index")) if own_ok else None
        own_progression = _number(own.get("progression_index")) if own_ok else None
        opp_defense = _number(opp.get("defense_index")) if opp_ok else None
        own_bench_attack = _number(own.get("bench_attack_index")) if own_ok else None
        own_bench_defense = _number(own.get("bench_defense_index")) if own_ok else None
        components = [(own_attack, 0.45), (own_creation, 0.25), (own_finishing, 0.20), (own_progression, 0.10)]
        components = [(v, w) for v, w in components if v is not None]
        own_attack_signal = math.exp(sum(math.log(max(0.75, min(1.15, v))) * w for v, w in components) / sum(w for _, w in components)) if components else 1.0
        defense_signal = (max(0.75, min(1.15, opp_defense)) ** -0.55) if opp_defense is not None else 1.0
        bench_components = [(v, w) for v, w in ((own_bench_attack, 0.6), (own_bench_defense, 0.4)) if v is not None]
        bench_signal = math.exp(sum(math.log(max(0.75, min(1.15, v))) * w for v, w in bench_components) / sum(w for _, w in bench_components)) if bench_components else 1.0
        bench_factor = max(0.985, min(1.015, 1.0 + 0.10 * (bench_signal - 1.0)))
        factor = max(0.90, min(1.10, own_attack_signal * defense_signal * bench_factor))
        return {"available": bool(own_ok or opp_ok), "factor": round(factor, 4),
                "own_attack_signal": round(own_attack_signal, 4),
                "opponent_defense_signal": round(defense_signal, 4),
                "bench_factor": round(bench_factor, 4), "own_lineup": own,
                "opponent_lineup": opp, "rotation_is_metadata_only": True}

    home_lineup_ctx = lineup_factor(home_lineup, away_lineup)
    away_lineup_ctx = lineup_factor(away_lineup, home_lineup)
    h_factor, a_factor = hs["index"] * hf * home_lineup_ctx["factor"], aws["index"] * af * away_lineup_ctx["factor"]
    return {
        "lambda_home": max(0.20, float(lambda_home) * h_factor),
        "lambda_away": max(0.20, float(lambda_away) * a_factor),
        "home_attack_style": hs, "away_attack_style": aws,
        "home_lineup_context": home_lineup_ctx, "away_lineup_context": away_lineup_ctx,
        "home_schedule": home_schedule or {"available": False},
        "away_schedule": away_schedule or {"available": False},
        "home_fatigue_factor": round(hf, 4), "away_fatigue_factor": round(af, 4),
        "home_context_factor": round(h_factor, 4), "away_context_factor": round(a_factor, 4),
        "home_lineup_factor": home_lineup_ctx["factor"], "away_lineup_factor": away_lineup_ctx["factor"],
        "match_importance": {"available": False, "reason": "缺少可靠积分榜/晋级形势接口，保持中性"},
        "lineup": {"handled_by": "existing_scheduled_lineup_strength_adjustment"},
    }
