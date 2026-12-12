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
        if str(mid) == str(target_match_id):
            continue
        if str(row.get("status") or "").upper() != "FINISHED":
            continue
        if row.get("home_score") is None or row.get("away_score") is None:
            continue
        h = str(row.get("home_team") or "").strip().casefold()
        a = str(row.get("away_team") or "").strip().casefold()
        if name not in (h, a):
            continue
        d = _date(row.get("match_date"))
        if d and d < target:
            previous.append(d)
    if not previous:
        return {"available": False, "rest_days": None, "matches_last_7d": None}
    previous.sort(reverse=True)
    rest_days = max(0.0, (target - previous[0]).total_seconds() / 86400.0)
    count_7d = sum(1 for d in previous if (target - d).total_seconds() <= 7 * 86400)
    return {"available": True, "rest_days": round(rest_days, 2),
            "matches_last_7d": count_7d}


def _profile_style_index(profile: Dict[str, Any], league_profiles: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    n = int(profile.get("accuracy_n") or 0)
    m = int(profile.get("matches") or 0)
    if m < 8 or n < 8:
        return {"available": False, "index": 1.0, "reliability": 0.0}
    keys = ("avg_shots", "avg_sot", "avg_possession")
    ratios = []
    for key in keys:
        value = _number(profile.get(key))
        peers = [_number(p.get(key)) for p in (league_profiles or {}).values()
                 if int(p.get("matches") or 0) >= 8 and _number(p.get(key)) is not None
                 and _number(p.get(key)) > 0]
        if value is None or value <= 0 or len(peers) < 4:
            continue
        baseline = sum(peers) / len(peers)
        if baseline > 0:
            # Possession is deliberately lower-impact than shot volume/quality.
            weight = 0.15 if key == "avg_possession" else 0.425
            ratios.append((max(0.75, min(1.25, value / baseline)), weight))
    if not ratios:
        return {"available": False, "index": 1.0, "reliability": 0.0}
    total_weight = sum(w for _, w in ratios)
    raw = math.exp(sum(math.log(r) * w for r, w in ratios) / total_weight)
    reliability = min(0.65, n / (n + 20.0))
    effective = 1.0 + reliability * (raw - 1.0)
    return {"available": True, "index": max(0.965, min(1.035, effective)),
            "reliability": round(reliability, 4), "matches": m, "accuracy_n": n}


def _fatigue_factor(schedule: Dict[str, Any]) -> float:
    if not schedule.get("available"):
        return 1.0
    rest = _number(schedule.get("rest_days"))
    count = int(schedule.get("matches_last_7d") or 0)
    if rest is None:
        return 1.0
    penalty = 0.0
    if rest < 2.5:
        penalty += 0.035
    elif rest < 3.5:
        penalty += 0.020
    if count >= 3:
        penalty += 0.020
    return max(0.94, 1.0 - penalty)


def apply_pre_match_context(
    lambda_home: float,
    lambda_away: float,
    home_profile: Optional[Dict[str, Any]] = None,
    away_profile: Optional[Dict[str, Any]] = None,
    all_profiles: Optional[Dict[str, Dict[str, Any]]] = None,
    home_schedule: Optional[Dict[str, Any]] = None,
    away_schedule: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Small, auditable context adjustments; missing data is exactly neutral."""
    profiles = all_profiles or {}
    home_style = _profile_style_index(home_profile or {}, profiles)
    away_style = _profile_style_index(away_profile or {}, profiles)
    home_fatigue = _fatigue_factor(home_schedule or {})
    away_fatigue = _fatigue_factor(away_schedule or {})
    h_factor = home_style["index"] * home_fatigue
    a_factor = away_style["index"] * away_fatigue
    return {
        "lambda_home": max(0.20, float(lambda_home) * h_factor),
        "lambda_away": max(0.20, float(lambda_away) * a_factor),
        "home_attack_style": home_style,
        "away_attack_style": away_style,
        "home_schedule": home_schedule or {"available": False},
        "away_schedule": away_schedule or {"available": False},
        "home_fatigue_factor": round(home_fatigue, 4),
        "away_fatigue_factor": round(away_fatigue, 4),
        "home_context_factor": round(h_factor, 4),
        "away_context_factor": round(a_factor, 4),
        "match_importance": {"available": False, "reason": "当前接口没有可靠积分榜/淘汰赛晋级形势字段，保持中性"},
        "lineup": {"handled_by": "existing_scheduled_lineup_strength_adjustment"},
    }
