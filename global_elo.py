"""Conservative global club Elo prior for DFIS.

The ratings are rebuilt from verified historical match results. Domestic results
learn club strength inside each league; cross-league cup results also move a
small league-level offset. The resulting Elo gap is a prior for the existing
lambda pair, not a second 1X2 model or an additional online learner.
"""
from __future__ import annotations

import math
import re
import unicodedata
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Optional

ELO_VERSION = "DFIS-global-elo-v1"
DEFAULT_ELO = 1500.0
ELO_K = 12.0
HOME_ADVANTAGE_ELO = 45.0
LEAGUE_SHIFT_K = 1.5
MIN_TEAM_MATCHES = 8
ELO_LOG_GOAL_COEFFICIENT = 0.60
ELO_BASE_WEIGHT = 0.90
MAX_LOG_LAMBDA_SHIFT = 0.14


def normalize_team_key(value: Any) -> str:
    """Normalize a club name for matching; do not fuzzy-match unrelated clubs."""
    raw = unicodedata.normalize("NFKD", str(value or "").strip().casefold())
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", raw).strip()


def _parse_datetime(value: Any) -> Optional[datetime]:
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


def _number(value: Any) -> Optional[float]:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _team_name(row: Dict[str, Any], side: str) -> str:
    value = row.get(f"{side}_team") or row.get(side)
    if isinstance(value, dict):
        value = value.get("canonical_name") or value.get("name")
    return str(value or "").strip()


def _competition_name(row: Dict[str, Any]) -> str:
    value = row.get("league") or row.get("competition") or ""
    if isinstance(value, dict):
        value = value.get("canonical_name") or value.get("name") or ""
    return str(value or "").strip()


def _competition_type(row: Dict[str, Any]) -> str:
    raw = str(row.get("competition_type") or "").strip().casefold()
    if raw in {"league", "domestic_league"}:
        return "league"
    if raw in {"cup", "euro", "international"}:
        return "cup"
    name = _competition_name(row).casefold()
    if "champions" in name or "europa" in name or "conference league" in name:
        return "cup"
    return "league" if "league" in name else "cup"


def _league_key(value: str) -> str:
    key = normalize_team_key(value)
    aliases = {
        "english premier league": "premier league",
        "england premier league": "premier league",
        "spanish la liga": "la liga",
        "italian serie a": "serie a",
        "german bundesliga": "bundesliga",
        "french ligue 1": "ligue 1",
    }
    return aliases.get(key, key)


def _league_pair_key(first: str, second: str) -> str:
    """Canonical key for direct evidence linking two competition levels."""
    left, right = sorted((_league_key(first), _league_key(second)))
    return f"{left}|{right}"


def _goal_margin_multiplier(goal_difference: int) -> float:
    if goal_difference <= 1:
        return 1.0
    return min(2.5, 1.0 + math.log(float(goal_difference)))


def build_global_elo_ratings(match_rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Replay historical results chronologically into one conservative Elo scale."""
    ordered = []
    for row in match_rows or []:
        if not isinstance(row, dict):
            continue
        kickoff = _parse_datetime(row.get("kickoff_at") or row.get("match_date"))
        home = _team_name(row, "home")
        away = _team_name(row, "away")
        home_score = _number(row.get("home_score") if row.get("home_score") is not None else row.get("hg"))
        away_score = _number(row.get("away_score") if row.get("away_score") is not None else row.get("ag"))
        if (
            kickoff is None
            or not home
            or not away
            or normalize_team_key(home) == normalize_team_key(away)
            or home_score is None
            or away_score is None
            or home_score < 0
            or away_score < 0
        ):
            continue
        competition = _competition_name(row)
        competition_type = _competition_type(row)
        ordered.append((
            kickoff,
            normalize_team_key(home),
            normalize_team_key(away),
            {
                "home_name": home,
                "away_name": away,
                "home_score": int(round(home_score)),
                "away_score": int(round(away_score)),
                "league": competition,
                "league_key": _league_key(competition) if competition_type == "league" else "",
                "competition_type": competition_type,
                "season": str(row.get("season") or "").strip(),
            },
        ))

    ordered.sort(key=lambda item: (item[0], item[1], item[2]))
    ratings: Dict[str, float] = {}
    names: Dict[str, str] = {}
    matches_played: Dict[str, int] = {}
    cross_league_played: Dict[str, int] = {}
    team_league: Dict[str, str] = {}
    team_season: Dict[str, str] = {}
    league_offsets: Dict[str, float] = {}
    league_cross_games: Dict[str, int] = {}
    league_pair_cross_games: Dict[str, int] = {}
    last_match_at: Dict[str, datetime] = {}
    league_last_match_at: Dict[str, datetime] = {}
    cross_league_match_count = 0

    for kickoff, home_key, away_key, row in ordered:
        home_league = row["league_key"] if row["competition_type"] == "league" else team_league.get(home_key, "")
        away_league = row["league_key"] if row["competition_type"] == "league" else team_league.get(away_key, "")

        # A returning club is gently pulled toward its division mean at a new
        # season. This prevents a three-year-old rating from dominating forever.
        for team_key, team_name, league_key in (
            (home_key, row["home_name"], home_league),
            (away_key, row["away_name"], away_league),
        ):
            names[team_key] = team_name
            ratings.setdefault(team_key, DEFAULT_ELO)
            if row["competition_type"] == "league" and league_key:
                season = row["season"]
                previous_season = team_season.get(team_key)
                previous_league = team_league.get(team_key)
                if season and previous_season and season != previous_season and previous_league == league_key:
                    peer_ratings = [
                        rating for other, rating in ratings.items()
                        if other != team_key and team_league.get(other) == league_key
                    ]
                    if peer_ratings:
                        division_mean = sum(peer_ratings) / len(peer_ratings)
                        ratings[team_key] = division_mean + 0.88 * (ratings[team_key] - division_mean)
                team_league[team_key] = league_key
                if season:
                    team_season[team_key] = season

        home_league = team_league.get(home_key, home_league)
        away_league = team_league.get(away_key, away_league)
        cross_league = bool(
            row["competition_type"] != "league"
            and home_league
            and away_league
            and home_league != away_league
        )

        home_rating = ratings[home_key] + league_offsets.get(home_league, 0.0)
        away_rating = ratings[away_key] + league_offsets.get(away_league, 0.0)
        expected_home = 1.0 / (
            1.0 + math.pow(10.0, -((home_rating - away_rating + HOME_ADVANTAGE_ELO) / 400.0))
        )
        if row["home_score"] > row["away_score"]:
            actual_home = 1.0
        elif row["home_score"] < row["away_score"]:
            actual_home = 0.0
        else:
            actual_home = 0.5

        residual = actual_home - expected_home
        margin = _goal_margin_multiplier(abs(row["home_score"] - row["away_score"]))
        # Faster adaptation for clubs with little history; mature clubs use K=12.
        sample_before = min(matches_played.get(home_key, 0), matches_played.get(away_key, 0))
        k_factor = 16.0 if sample_before < 8 else ELO_K
        delta = k_factor * margin * residual
        ratings[home_key] += delta
        ratings[away_key] -= delta

        if cross_league:
            league_shift = LEAGUE_SHIFT_K * residual
            league_offsets[home_league] = league_offsets.get(home_league, 0.0) + league_shift
            league_offsets[away_league] = league_offsets.get(away_league, 0.0) - league_shift
            league_cross_games[home_league] = league_cross_games.get(home_league, 0) + 1
            league_cross_games[away_league] = league_cross_games.get(away_league, 0) + 1
            pair_key = _league_pair_key(home_league, away_league)
            league_pair_cross_games[pair_key] = league_pair_cross_games.get(pair_key, 0) + 1
            cross_league_played[home_key] = cross_league_played.get(home_key, 0) + 1
            cross_league_played[away_key] = cross_league_played.get(away_key, 0) + 1
            cross_league_match_count += 1

        matches_played[home_key] = matches_played.get(home_key, 0) + 1
        matches_played[away_key] = matches_played.get(away_key, 0) + 1
        last_match_at[home_key] = kickoff
        last_match_at[away_key] = kickoff
        if row["competition_type"] == "league":
            if home_league:
                league_last_match_at[home_key] = kickoff
            if away_league:
                league_last_match_at[away_key] = kickoff

    teams = {}
    for team_key, rating in ratings.items():
        league_key = team_league.get(team_key, "")
        teams[team_key] = {
            "name": names.get(team_key, team_key),
            "rating": round(rating + league_offsets.get(league_key, 0.0), 2),
            "team_rating": round(rating, 2),
            "league": league_key,
            "matches": matches_played.get(team_key, 0),
            "cross_league_matches": cross_league_played.get(team_key, 0),
            "last_match_at": last_match_at[team_key].isoformat() if team_key in last_match_at else None,
            "league_last_match_at": league_last_match_at[team_key].isoformat() if team_key in league_last_match_at else None,
        }

    return {
        "version": ELO_VERSION,
        "matches_used": len(ordered),
        "rated_teams": len(teams),
        "cross_league_matches": cross_league_match_count,
        "teams": teams,
        "league_offsets": {key: round(value, 3) for key, value in league_offsets.items()},
        "league_cross_games": league_cross_games,
        "league_pair_cross_games": league_pair_cross_games,
    }


def merge_external_elo_results(
    match_rows: Iterable[Dict[str, Any]],
    external_rows: Iterable[Dict[str, Any]],
    aliases: Optional[Dict[str, str]] = None,
    canonical_names: Optional[Iterable[str]] = None,
    as_of: Any = None,
) -> tuple[list[Dict[str, Any]], Dict[str, int]]:
    """Merge license-cleared, date-only historical results into the Elo input.

    External match dates do not include kickoff times. They are placed at the
    end of their UTC calendar day so a historical prediction on that same day
    can never accidentally consume a result that may have happened later.
    Same-day and future external rows are excluded until the next UTC day.
    Duplicate fixtures already present in the canonical match table are skipped.
    """
    combined = [dict(row) for row in (match_rows or []) if isinstance(row, dict)]
    alias_map = {
        normalize_team_key(key): normalize_team_key(value)
        for key, value in (aliases or {}).items()
        if normalize_team_key(key) and normalize_team_key(value)
    }
    canonical_by_key = {
        normalize_team_key(name): str(name).strip()
        for name in (canonical_names or [])
        if str(name or "").strip()
    }

    def canonical_name(value: Any) -> str:
        raw = str(value or "").strip()
        key = normalize_team_key(raw)
        canonical_key = alias_map.get(key, key)
        return canonical_by_key.get(canonical_key, raw)

    def signature(row: Dict[str, Any]) -> Optional[tuple[Any, ...]]:
        kickoff = _parse_datetime(row.get("kickoff_at") or row.get("match_date"))
        home = _team_name(row, "home")
        away = _team_name(row, "away")
        home_score = _number(row.get("home_score") if row.get("home_score") is not None else row.get("hg"))
        away_score = _number(row.get("away_score") if row.get("away_score") is not None else row.get("ag"))
        if kickoff is None or not home or not away or home_score is None or away_score is None:
            return None
        return (
            kickoff.date().isoformat(),
            normalize_team_key(canonical_name(home)),
            normalize_team_key(canonical_name(away)),
            int(round(home_score)),
            int(round(away_score)),
        )

    seen = {key for row in combined if (key := signature(row)) is not None}
    now = _parse_datetime(as_of) or datetime.now(timezone.utc)
    stats = {
        "external_rows_seen": 0,
        "external_rows_added": 0,
        "external_rows_duplicate": 0,
        "external_rows_same_day_or_future": 0,
        "external_rows_invalid": 0,
    }

    for source_row in external_rows or []:
        if not isinstance(source_row, dict):
            stats["external_rows_invalid"] += 1
            continue
        stats["external_rows_seen"] += 1
        kickoff = _parse_datetime(source_row.get("kickoff_at") or source_row.get("match_date"))
        home = canonical_name(source_row.get("home_team") or source_row.get("home"))
        away = canonical_name(source_row.get("away_team") or source_row.get("away"))
        home_score = _number(source_row.get("home_score") if source_row.get("home_score") is not None else source_row.get("hg"))
        away_score = _number(source_row.get("away_score") if source_row.get("away_score") is not None else source_row.get("ag"))
        if (
            kickoff is None
            or not home
            or not away
            or normalize_team_key(home) == normalize_team_key(away)
            or home_score is None
            or away_score is None
            or home_score < 0
            or away_score < 0
        ):
            stats["external_rows_invalid"] += 1
            continue
        # The source provides dates, not kick-off times. Excluding today's rows
        # avoids look-ahead leakage for fixtures later on the same UTC date.
        if kickoff.date() >= now.date():
            stats["external_rows_same_day_or_future"] += 1
            continue
        day_end = datetime(
            kickoff.year, kickoff.month, kickoff.day,
            23, 59, 59, tzinfo=timezone.utc,
        )
        row = {
            "kickoff_at": day_end.isoformat(),
            "home_team": home,
            "away_team": away,
            "home_score": int(round(home_score)),
            "away_score": int(round(away_score)),
            "league": str(source_row.get("competition") or source_row.get("league") or ""),
            "competition_type": str(source_row.get("competition_type") or "league"),
            "season": str(source_row.get("season") or ""),
        }
        key = signature(row)
        if key is None:
            stats["external_rows_invalid"] += 1
            continue
        if key in seen:
            stats["external_rows_duplicate"] += 1
            continue
        seen.add(key)
        combined.append(row)
        stats["external_rows_added"] += 1

    return combined, stats


def _local_rating_reliability(local_record: Any) -> float:
    if not isinstance(local_record, dict):
        return 0.0
    try:
        count = max(0, int(local_record.get("matches_learned") or 0))
    except (TypeError, ValueError):
        count = 0
    return count / (count + 5.0) if count else 0.0


def _team_age_reliability(record: Dict[str, Any], target_date: Any) -> float:
    try:
        matches = max(0, int(record.get("matches") or 0))
    except (TypeError, ValueError):
        matches = 0
    sample_reliability = matches / (matches + 12.0) if matches else 0.0
    last_match = _parse_datetime(record.get("last_match_at"))
    target = _parse_datetime(target_date) or datetime.now(timezone.utc)
    if last_match is None:
        return 0.0
    age_days = max(0.0, (target - last_match).total_seconds() / 86400.0)
    freshness = math.exp(-age_days / 900.0)
    return sample_reliability * freshness


def apply_global_elo_lambda_adjustment(
    lambda_home: float,
    lambda_away: float,
    home_team: str,
    away_team: str,
    elo_data: Optional[Dict[str, Any]] = None,
    local_ratings: Optional[Dict[str, Any]] = None,
    target_date: Any = None,
    current_league_overrides: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Apply a bounded Elo prior to the existing lambda pair without adding goals."""
    home_lambda = max(0.0, float(lambda_home))
    away_lambda = max(0.0, float(lambda_away))
    base_total = home_lambda + away_lambda
    no_change = {
        "lambda_home": home_lambda,
        "lambda_away": away_lambda,
        "diagnostics": {
            "version": ELO_VERSION,
            "applied": False,
            "reason": "unavailable",
            "elo_gap": None,
            "lambda_log_shift": 0.0,
        },
    }
    data = elo_data or {}
    teams = data.get("teams") if isinstance(data, dict) else None
    if not isinstance(teams, dict) or base_total <= 0.0:
        return no_change

    aliases = data.get("aliases") or {}
    home_key = normalize_team_key(home_team)
    away_key = normalize_team_key(away_team)
    home_record = teams.get(home_key) or teams.get(str(aliases.get(home_key) or ""))
    away_record = teams.get(away_key) or teams.get(str(aliases.get(away_key) or ""))
    if not isinstance(home_record, dict) or not isinstance(away_record, dict):
        no_change["diagnostics"]["reason"] = "team_not_in_historical_database"
        return no_change

    current_overrides = {
        normalize_team_key(team): _league_key(str(league))
        for team, league in (current_league_overrides or {}).items()
        if normalize_team_key(team) and str(league or "").strip()
    }
    home_current_league = current_overrides.get(home_key)
    away_current_league = current_overrides.get(away_key)
    home_historical_league = _league_key(str(home_record.get("league") or ""))
    away_historical_league = _league_key(str(away_record.get("league") or ""))
    if (
        (home_current_league and home_historical_league and home_current_league != home_historical_league)
        or (away_current_league and away_historical_league and away_current_league != away_historical_league)
    ):
        no_change["diagnostics"].update({
            "reason": "current_league_differs_from_elo_history",
            "home_historical_league": home_historical_league,
            "away_historical_league": away_historical_league,
            "home_current_league": home_current_league,
            "away_current_league": away_current_league,
        })
        return no_change

    # Never use a team's later results to score a historical prediction.
    # This matters for forced re-runs and chronological backtests; ordinary
    # future fixtures pass because their target kickoff follows both last games.
    target = _parse_datetime(target_date)
    home_last = _parse_datetime(home_record.get("last_match_at"))
    away_last = _parse_datetime(away_record.get("last_match_at"))
    if target is not None and (
        (home_last is not None and home_last >= target)
        or (away_last is not None and away_last >= target)
    ):
        no_change["diagnostics"]["reason"] = "historical_target_would_use_future_elo_data"
        return no_change

    home_matches = int(home_record.get("matches") or 0)
    away_matches = int(away_record.get("matches") or 0)
    if home_matches < MIN_TEAM_MATCHES or away_matches < MIN_TEAM_MATCHES:
        no_change["diagnostics"]["reason"] = "insufficient_team_history"
        return no_change

    home_league = str(home_record.get("league") or "")
    away_league = str(away_record.get("league") or "")
    cross_confidence = 1.0
    pair_link_count = 0
    home_league_freshness = 1.0
    away_league_freshness = 1.0
    if home_league and away_league and home_league != away_league:
        pair_counts = data.get("league_pair_cross_games") or {}
        pair_link_count = int(pair_counts.get(_league_pair_key(home_league, away_league)) or 0)
        cross_confidence = min(0.75, pair_link_count / (pair_link_count + 6.0)) if pair_link_count else 0.0
        if pair_link_count <= 0 or cross_confidence < 0.15:
            no_change["diagnostics"]["reason"] = "cross_league_pair_not_connected"
            no_change["diagnostics"]["league_pair_cross_games"] = pair_link_count
            return no_change

        target_for_freshness = _parse_datetime(target_date) or datetime.now(timezone.utc)
        for record, key in ((home_record, "home"), (away_record, "away")):
            league_last = _parse_datetime(record.get("league_last_match_at") or record.get("last_match_at"))
            if league_last is not None:
                age_days = max(0.0, (target_for_freshness - league_last).total_seconds() / 86400.0)
                freshness = math.exp(-age_days / 540.0)
            else:
                freshness = 0.0
            if key == "home":
                home_league_freshness = freshness
            else:
                away_league_freshness = freshness
        cross_confidence *= min(home_league_freshness, away_league_freshness)
        if cross_confidence < 0.15:
            no_change["diagnostics"].update({
                "reason": "cross_league_pair_stale_or_low_freshness",
                "league_pair_cross_games": pair_link_count,
                "cross_league_confidence": round(cross_confidence, 4),
                "home_league_freshness": round(home_league_freshness, 4),
                "away_league_freshness": round(away_league_freshness, 4),
            })
            return no_change
    elif not home_league or not away_league:
        no_change["diagnostics"]["reason"] = "team_league_unresolved"
        return no_change

    home_conf = _team_age_reliability(home_record, target_date)
    away_conf = _team_age_reliability(away_record, target_date)
    pair_confidence = math.sqrt(max(0.0, home_conf * away_conf))
    local = local_ratings or {}
    local_confidence = 0.5 * (
        _local_rating_reliability(local.get(home_team))
        + _local_rating_reliability(local.get(away_team))
    )
    # Existing short-window team_ratings already learn from results. As those
    # samples grow, this independent long-window prior is gradually shrunk.
    prior_weight = ELO_BASE_WEIGHT * (1.0 - 0.65 * local_confidence)
    gap = float(home_record.get("rating") or DEFAULT_ELO) - float(away_record.get("rating") or DEFAULT_ELO)
    log_shift = ELO_LOG_GOAL_COEFFICIENT * (gap / 800.0) * pair_confidence * prior_weight * cross_confidence
    log_shift = max(-MAX_LOG_LAMBDA_SHIFT, min(MAX_LOG_LAMBDA_SHIFT, log_shift))

    # Redistribute, rather than inflate, the already-estimated total goal rate.
    base_log_odds = math.log(max(1e-9, home_lambda) / max(1e-9, away_lambda))
    shifted_log_odds = max(-12.0, min(12.0, base_log_odds + 2.0 * log_shift))
    home_share = 1.0 / (1.0 + math.exp(-shifted_log_odds))
    adjusted_home = base_total * home_share
    adjusted_away = base_total - adjusted_home

    diagnostics = {
        "version": ELO_VERSION,
        "applied": abs(log_shift) > 1e-9,
        "reason": "applied" if abs(log_shift) > 1e-9 else "neutral_elo_gap",
        "home_elo": round(float(home_record.get("rating") or DEFAULT_ELO), 1),
        "away_elo": round(float(away_record.get("rating") or DEFAULT_ELO), 1),
        "elo_gap": round(gap, 1),
        "home_matches": home_matches,
        "away_matches": away_matches,
        "home_league": home_league,
        "away_league": away_league,
        "home_reliability": round(home_conf, 4),
        "away_reliability": round(away_conf, 4),
        "cross_league_confidence": round(cross_confidence, 4),
        "league_pair_cross_games": pair_link_count,
        "home_league_freshness": round(home_league_freshness, 4),
        "away_league_freshness": round(away_league_freshness, 4),
        "home_current_league": home_current_league or home_league,
        "away_current_league": away_current_league or away_league,
        "local_rating_reliability": round(local_confidence, 4),
        "prior_weight": round(prior_weight, 4),
        "lambda_log_shift": round(log_shift, 5),
        "lambda_home_before": round(home_lambda, 5),
        "lambda_away_before": round(away_lambda, 5),
        "lambda_home_after": round(adjusted_home, 5),
        "lambda_away_after": round(adjusted_away, 5),
        "total_goals_preserved": round(adjusted_home + adjusted_away, 6),
    }
    return {
        "lambda_home": adjusted_home,
        "lambda_away": adjusted_away,
        "diagnostics": diagnostics,
    }
