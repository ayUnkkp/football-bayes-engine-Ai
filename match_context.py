"""Conservative pre-match context modifiers using already stored DFIS data."""
import math
import re
import unicodedata
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple


def _number(value: Any) -> Optional[float]:
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _normalise_venue_identity(value: Any) -> str:
    raw = unicodedata.normalize("NFKD", str(value or "").strip().casefold())
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", raw).strip()


# Explicit venue ownership aliases used only when the provider's nominal home
# team differs from the club whose stadium is hosting the fixture. Add entries
# only when a reliable fixture source confirms the ground and the host club.
_VENUE_HOST_CLUB_ALIASES = {
    "stade de la meinau": {
        "strasbourg", "rc strasbourg", "rc strasbourg alsace",
        "racing club de strasbourg", "racing club de strasbourg alsace",
    },
}


def resolve_venue_advantage_side(
    venue_name: Any,
    home_team: Any,
    away_team: Any,
    neutral_site: bool = False,
) -> str:
    """Resolve which listed team receives the venue advantage.

    The provider's homeAway flag identifies the cup-draw/home designation, not
    necessarily the stadium host when a tie is inverted. Unknown venues keep
    the provider's home designation; only explicit, verified venue ownership
    can reverse it. Neutral-site confirmation always takes precedence.
    """
    if neutral_site:
        return "neutral"
    venue_key = _normalise_venue_identity(venue_name)
    host_aliases = _VENUE_HOST_CLUB_ALIASES.get(venue_key)
    if not host_aliases:
        return "home"

    home_key = _normalise_venue_identity(home_team)
    away_key = _normalise_venue_identity(away_team)
    home_is_host = any(alias in home_key or home_key in alias for alias in host_aliases)
    away_is_host = any(alias in away_key or away_key in alias for alias in host_aliases)
    if away_is_host and not home_is_host:
        return "away"
    if home_is_host and not away_is_host:
        return "home"
    return "home"


def neutral_site_goal_baselines(
    avg_home: Any,
    avg_away: Any,
    neutral_site: bool = False,
    venue_advantage_side: str = "home",
) -> Tuple[float, float]:
    """Apply the league venue split to the team that actually hosts the fixture."""
    home = _number(avg_home)
    away = _number(avg_away)
    if home is None or home < 0:
        home = 1.0
    if away is None or away < 0:
        away = 1.0
    if neutral_site or str(venue_advantage_side or "").strip().casefold() == "neutral":
        shared = (home + away) / 2.0
        return shared, shared
    if str(venue_advantage_side or "home").strip().casefold() == "away":
        return away, home
    return home, away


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


def _player_key(value: Any) -> str:
    import unicodedata
    raw = unicodedata.normalize("NFKD", str(value or "").casefold())
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", "", raw)


def _injury_absence_probability(status: Any) -> float:
    value = re.sub(r"[^a-z]+", " ", str(status or "").casefold()).strip()
    if not value:
        return 0.0
    if any(token in value for token in ("suspend", "banned", "suspension")):
        return 0.0
    if value == "not out" or value.startswith("not out "):
        return 0.0
    status_tokens = set(value.split())
    if (
        "out" in status_tokens
        or any(token in value for token in (
            "ruled out", "injured reserve", "long term", "surgery",
            "unavailable", "will miss", "not expected to play",
        ))
    ):
        return 1.0
    if "doubtful" in value or "unlikely" in value:
        return 0.75
    if "questionable" in value or "day to day" in value or "late test" in value:
        return 0.45
    if "probable" in value or "expected back" in value:
        return 0.15
    if value in ("injured", "injury"):
        return 0.70
    return 0.0


def _profile_for_injured_player(
    injury: Dict[str, Any],
    profiles: Dict[str, Dict[str, Any]],
    id_lookup: Dict[str, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    athlete_id = str(injury.get("athlete_id") or "").strip()
    if athlete_id and athlete_id in id_lookup:
        return id_lookup[athlete_id]
    target = _player_key(injury.get("athlete_name") or injury.get("name"))
    if not target:
        return None
    return profiles.get(target)


def _injury_role_weights(position: Any) -> Tuple[float, float]:
    pos = re.sub(r"[^A-Z]", "", str(position or "").upper())
    if pos in ("GK", "G", "GOALKEEPER"):
        return 0.0, 1.0
    if pos in ("ST", "CF", "FW", "F", "LW", "RW", "SS", "RF", "LF"):
        return 1.0, 0.15
    if pos in ("CB", "DF", "LB", "RB", "LWB", "RWB", "D", "WB"):
        return 0.30, 1.0
    if pos in ("DM", "CDM", "LDM", "RDM"):
        return 0.55, 0.85
    if pos in ("AM", "CAM", "LAM", "RAM"):
        return 0.90, 0.40
    return 0.70, 0.60


def calculate_pre_match_injury_adjustment(
    injury_context: Optional[Dict[str, Any]],
    player_profiles: Optional[Dict[str, Dict[str, Any]]] = None,
    lineup_confirmed: bool = False,
) -> Dict[str, Any]:
    """Apply conservative, profile-backed injury losses to pre-match lambdas only.

    Only explicit ESPN injury statuses are eligible. A player must match a
    leakage-safe/season player profile with minutes and reliability data;
    unknown names, unknown statuses and news-only claims are diagnostic-only.
    """
    context = injury_context if isinstance(injury_context, dict) else {}
    available = bool(context.get("available"))
    result: Dict[str, Any] = {
        "available": available,
        "source": context.get("source") or "unavailable",
        "home": {"reported": 0, "matched": 0, "applied": 0},
        "away": {"reported": 0, "matched": 0, "applied": 0},
        "home_attack_factor": 1.0,
        "away_attack_factor": 1.0,
        "home_defence_factor": 1.0,
        "away_defence_factor": 1.0,
        "home_lambda_factor": 1.0,
        "away_lambda_factor": 1.0,
        "applied": False,
        "reason": "injury_feed_unavailable" if not available else "no_reported_injuries",
        "players": [],
        "unmatched_players": [],
    }
    if not available:
        return result

    home_records = (context.get("home") or {}).get("players") or []
    away_records = (context.get("away") or {}).get("players") or []
    result["home"]["reported"] = len(home_records)
    result["away"]["reported"] = len(away_records)
    if lineup_confirmed:
        result["reason"] = "confirmed_lineup_already_reflects_availability"
        return result
    if not home_records and not away_records:
        return result

    profiles = {
        _player_key(name): profile
        for name, profile in (player_profiles or {}).items()
        if _player_key(name) and isinstance(profile, dict)
    }
    id_lookup = {
        str(profile.get("athlete_id")).strip(): profile
        for profile in profiles.values()
        if str(profile.get("athlete_id") or "").strip()
    }

    totals = {
        "home": {"attack": 0.0, "defence": 0.0},
        "away": {"attack": 0.0, "defence": 0.0},
    }
    for side, records in (("home", home_records), ("away", away_records)):
        seen = set()
        for injury in records:
            if not isinstance(injury, dict):
                continue
            athlete_id = str(injury.get("athlete_id") or "").strip()
            athlete_name = str(injury.get("athlete_name") or injury.get("name") or "").strip()
            identity = athlete_id or _player_key(athlete_name)
            if not identity or identity in seen:
                continue
            seen.add(identity)

            absence = _injury_absence_probability(injury.get("status"))
            if absence <= 0.0:
                result["unmatched_players"].append({
                    "team": side, "player": athlete_name,
                    "reason": "status_not_confirmed_as_unavailable",
                })
                continue

            profile = _profile_for_injured_player(injury, profiles, id_lookup)
            if not profile:
                result["unmatched_players"].append({
                    "team": side, "player": athlete_name,
                    "reason": "player_profile_missing",
                })
                continue

            try:
                minutes = float(profile.get("minutes") or profile.get("raw_minutes") or 0.0)
                appearances = float(profile.get("appearances") or profile.get("matches") or 0.0)
                reliability = float(profile.get("reliability") or 0.0)
            except (TypeError, ValueError):
                continue
            if minutes <= 0.0 or appearances <= 0.0 or reliability <= 0.0:
                result["unmatched_players"].append({
                    "team": side, "player": athlete_name,
                    "reason": "insufficient_player_minutes_or_reliability",
                })
                continue

            avg_minutes = min(90.0, minutes / appearances)
            minutes_share = max(0.0, min(1.0, avg_minutes / 75.0))
            reliability = max(0.0, min(0.82, reliability))
            position = injury.get("position") or profile.get("position")
            attack_role, defence_role = _injury_role_weights(position)

            def score_gap(dimension: str) -> float:
                value = _number(profile.get(dimension))
                if value is None:
                    return 0.0
                # 0.72 is the profile builder's neutral/replacement fallback.
                return max(0.0, min(1.0, (value - 0.72) / 0.38))

            attack_dimensions = (
                ("attack", 0.45), ("creation", 0.25),
                ("finishing", 0.20), ("progression", 0.10),
            )
            usable_attack = [
                (score_gap(dimension), weight)
                for dimension, weight in attack_dimensions
                if _number(profile.get(dimension)) is not None
            ]
            attack_quality = (
                sum(v * w for v, w in usable_attack) / sum(w for _, w in usable_attack)
                if usable_attack else 0.0
            )
            defence_dimension = "goalkeeping" if str(position or "").upper() in ("GK", "G", "GOALKEEPER") else "defense"
            defence_quality = score_gap(defence_dimension)
            exposure = absence * minutes_share * reliability
            attack_loss = exposure * attack_quality * attack_role
            defence_loss = exposure * defence_quality * defence_role
            totals[side]["attack"] += attack_loss
            totals[side]["defence"] += defence_loss
            result[side]["matched"] += 1
            if attack_loss > 0.0 or defence_loss > 0.0:
                result[side]["applied"] += 1
            result["players"].append({
                "team": side,
                "player": athlete_name,
                "status": str(injury.get("status") or ""),
                "absence_probability": round(absence, 3),
                "average_minutes": round(avg_minutes, 1),
                "profile_reliability": round(reliability, 3),
                "attack_contribution": round(attack_loss, 4),
                "defence_contribution": round(defence_loss, 4),
                "source": injury.get("source") or context.get("source"),
            })

    # One fully profiled regular's absence should have a visible but bounded
    # effect; multiple injuries accumulate sub-linearly through the square root.
    def bounded_penalty(value: float, cap: float = 0.10) -> float:
        return min(cap, 0.05 * math.sqrt(max(0.0, value)))

    home_attack_penalty = bounded_penalty(totals["home"]["attack"])
    away_attack_penalty = bounded_penalty(totals["away"]["attack"])
    home_defence_penalty = bounded_penalty(totals["home"]["defence"])
    away_defence_penalty = bounded_penalty(totals["away"]["defence"])

    result["home_attack_factor"] = round(1.0 - home_attack_penalty, 4)
    result["away_attack_factor"] = round(1.0 - away_attack_penalty, 4)
    result["home_defence_factor"] = round(1.0 + home_defence_penalty, 4)
    result["away_defence_factor"] = round(1.0 + away_defence_penalty, 4)
    result["home_lambda_factor"] = round(
        result["home_attack_factor"] * result["away_defence_factor"], 4
    )
    result["away_lambda_factor"] = round(
        result["away_attack_factor"] * result["home_defence_factor"], 4
    )
    result["applied"] = bool(
        result["home"]["applied"] or result["away"]["applied"]
    )
    result["reason"] = "profile_backed_injury_adjustment_applied" if result["applied"] else "no_profile_backed_impact"
    return result


def apply_pre_match_context(lambda_home: float, lambda_away: float,
                            home_profile: Optional[Dict[str, Any]] = None,
                            away_profile: Optional[Dict[str, Any]] = None,
                            all_profiles: Optional[Dict[str, Dict[str, Any]]] = None,
                            home_schedule: Optional[Dict[str, Any]] = None,
                            away_schedule: Optional[Dict[str, Any]] = None,
                            home_lineup: Optional[Dict[str, Any]] = None,
                            away_lineup: Optional[Dict[str, Any]] = None,
                            injury_context: Optional[Dict[str, Any]] = None,
                            player_profiles: Optional[Dict[str, Dict[str, Any]]] = None,
                            lineup_confirmed: bool = False) -> Dict[str, Any]:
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
        # Player-level ability is estimated and often sparsely covered.
        # Keep official-XI influence bounded: a confirmed team sheet must not
        # overturn long-run club strength or recent-form evidence on its own.
        factor = max(0.96, min(1.04, own_attack_signal * defense_signal * bench_factor))
        return {"available": bool(own_ok or opp_ok), "factor": round(factor, 4),
                "own_attack_signal": round(own_attack_signal, 4),
                "opponent_defense_signal": round(defense_signal, 4),
                "bench_factor": round(bench_factor, 4), "own_lineup": own,
                "opponent_lineup": opp, "rotation_is_metadata_only": True}

    home_lineup_ctx = lineup_factor(home_lineup, away_lineup)
    away_lineup_ctx = lineup_factor(away_lineup, home_lineup)
    injury_result = calculate_pre_match_injury_adjustment(
        injury_context, player_profiles, lineup_confirmed=bool(lineup_confirmed)
    )
    injury_h = float(injury_result.get("home_lambda_factor") or 1.0)
    injury_a = float(injury_result.get("away_lambda_factor") or 1.0)
    h_factor, a_factor = (
        hs["index"] * hf * home_lineup_ctx["factor"] * injury_h,
        aws["index"] * af * away_lineup_ctx["factor"] * injury_a,
    )
    return {
        "lambda_home": max(0.20, float(lambda_home) * h_factor),
        "lambda_away": max(0.20, float(lambda_away) * a_factor),
        "injury_context": injury_result,
        "home_attack_style": hs, "away_attack_style": aws,
        "home_lineup_context": home_lineup_ctx, "away_lineup_context": away_lineup_ctx,
        "home_schedule": home_schedule or {"available": False},
        "away_schedule": away_schedule or {"available": False},
        "home_fatigue_factor": round(hf, 4), "away_fatigue_factor": round(af, 4),
        "home_context_factor": round(h_factor, 4), "away_context_factor": round(a_factor, 4),
        "home_lineup_factor": home_lineup_ctx["factor"], "away_lineup_factor": away_lineup_ctx["factor"],
        "home_injury_factor": round(injury_h, 4), "away_injury_factor": round(injury_a, 4),
        "match_importance": {"available": False, "reason": "缺少可靠积分榜/晋级形势接口，保持中性"},
        "lineup": {"handled_by": "existing_scheduled_lineup_strength_adjustment"},
    }
