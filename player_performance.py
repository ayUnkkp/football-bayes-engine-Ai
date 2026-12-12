"""Match-level ESPN soccer player performance extraction.

The summary boxscore is the source of truth for one match. Missing fields remain
None; this module never fills an absent statistic with zero or season aggregates.
"""
import math
import re
from typing import Any, Dict, List, Optional, Tuple


_FIELD_ALIASES = {
    "minutes": ("minutes", "minutesplayed", "mins", "min"),
    "goals": ("goals", "totalgoals"),
    "assists": ("assists", "goalassists", "totalassists"),
    "shots": ("totalshots", "shots", "shotstotal"),
    "shots_on_target": ("shotsontarget", "shotsongoal"),
    "key_passes": ("keypasses", "chancescreated"),
    "tackles": ("totaltackles", "tackles", "wontackles"),
    "interceptions": ("interceptions",),
    "clearances": ("clearances",),
    "blocked_shots": ("blockedshots", "blocks"),
    "progressive_passes": ("progressivepasses",),
    "progressive_carries": ("progressivecarries",),
    "successful_dribbles": ("successfuldribbles", "dribblescompleted"),
    "passes_completed": ("passescompleted", "accuratepasses"),
    "saves": ("saves", "goalkeepersaves"),
    "save_percentage": ("savepercentage", "savepct", "savespercentage"),
    "clean_sheets": ("cleansheets",),
    "goals_against": ("goalsagainst", "goalsconceded"),
    "yellow_cards": ("yellowcards",),
    "red_cards": ("redcards",),
    "fouls_committed": ("foulscommitted", "fouls"),
    "offsides": ("offsides",),
    "crosses": ("crosses", "totalcrosses"),
}


def _key(value: Any) -> str:
    if isinstance(value, dict):
        value = value.get("name") or value.get("displayName") or value.get("abbreviation") or value.get("key")
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    raw = str(value).strip().replace(",", "").replace("%", "").replace("′", "").replace("'", "")
    if not raw:
        return None
    if not re.fullmatch(r"[-+]?\d+(?:\.\d+)?", raw):
        return None
    try:
        number = float(raw)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _category_keys(category: Dict[str, Any]) -> List[str]:
    raw = category.get("keys") or category.get("names") or category.get("labels") or []
    return [_key(item) for item in raw]


def _row_stats(row: Dict[str, Any], keys: List[str]) -> Dict[str, Any]:
    values = row.get("stats")
    if values is None:
        values = row.get("statistics")
    result: Dict[str, Any] = {}
    if isinstance(values, dict):
        for name, value in values.items():
            result[_key(name)] = value
    elif isinstance(values, list):
        if values and all(isinstance(item, dict) for item in values):
            for item in values:
                name = item.get("name") or item.get("displayName") or item.get("key") or item.get("abbreviation")
                value = item.get("value")
                if value is None:
                    value = item.get("displayValue")
                if name is not None and value is not None:
                    result[_key(name)] = value
        else:
            for name, value in zip(keys, values):
                if name and value is not None and str(value).strip() not in ("", "--", "-"):
                    result[name] = value
    return result


def _roster_index(summary_data: Dict[str, Any], home_team_id: str) -> Dict[str, Dict[str, Any]]:
    index: Dict[str, Dict[str, Any]] = {}
    for roster in summary_data.get("rosters") or []:
        team = roster.get("team") or {}
        team_id = str(team.get("id") or "")
        is_home = (
            team_id == str(home_team_id)
            if team_id and home_team_id
            else roster.get("homeAway") == "home"
        )
        for entry in roster.get("roster") or []:
            athlete = entry.get("athlete") or {}
            athlete_id = str(athlete.get("id") or "").strip()
            if not athlete_id:
                continue
            position = entry.get("position") or athlete.get("position") or {}
            index[athlete_id] = {
                "starter": bool(entry.get("starter")),
                "position": position.get("abbreviation") or position.get("displayName"),
                "jersey": athlete.get("jersey") or entry.get("jersey"),
                "team_id": team_id or None,
                "team_side": "home" if is_home else "away",
            }
    return index


def _clock_minute(value: Any) -> Optional[float]:
    """Parse ESPN substitution clock values such as 67', 45'+2' or 90:00."""
    if isinstance(value, dict):
        clock = value.get("clock") or {}
        value = clock.get("displayValue") or value.get("displayValue") or value.get("text")
    if value is None:
        return None
    match = re.search(r"(\d{1,3})(?:\s*\+\s*(\d{1,2}))?", str(value).strip())
    if not match:
        return None
    try:
        return float(int(match.group(1)) + int(match.group(2) or 0))
    except (TypeError, ValueError):
        return None


def _roster_minutes(entry: Dict[str, Any]) -> Optional[float]:
    """Use explicit ESPN minutes, then infer from the player's substitution plays."""
    stats = _row_stats(entry, [])
    for key in ("minutes", "minutesplayed", "mins"):
        value = _number(stats.get(key))
        if value is not None:
            return value

    starter = bool(entry.get("starter"))
    sub_in = entry.get("subbedIn")
    sub_out = entry.get("subbedOut")
    in_did = bool(sub_in.get("didSub")) if isinstance(sub_in, dict) else bool(sub_in)
    out_did = bool(sub_out.get("didSub")) if isinstance(sub_out, dict) else bool(sub_out)
    in_minute = _clock_minute(sub_in) if isinstance(sub_in, dict) and in_did else None
    out_minute = _clock_minute(sub_out) if isinstance(sub_out, dict) and out_did else None

    # ESPN often represents subbedIn/subbedOut as booleans and places the
    # actual substitution clock in roster[].plays[].substitution.
    play_minutes: List[float] = []
    for play in entry.get("plays") or []:
        if not isinstance(play, dict) or not play.get("substitution"):
            continue
        substitution = play.get("substitution")
        minute = _clock_minute(substitution if isinstance(substitution, dict) else play)
        if minute is None:
            minute = _clock_minute(play)
        if minute is not None:
            play_minutes.append(minute)
    play_minutes.sort()
    if in_did and in_minute is None and play_minutes:
        in_minute = play_minutes[0]
    if out_did and out_minute is None and play_minutes:
        out_minute = play_minutes[-1]

    if out_did and out_minute is None:
        return None
    if starter:
        return max(0.0, out_minute if out_minute is not None else 90.0)
    if in_did and in_minute is not None:
        return max(0.0, (out_minute if out_minute is not None else 90.0) - in_minute)
    return None

def extract_player_match_performances(
    summary_data: Dict[str, Any], home_team_id: str
) -> Dict[str, Dict[str, Any]]:
    """Extract per-player match rows from ESPN soccer rosters and boxscore payloads.

    ESPN soccer summaries commonly put individual rows under rosters[].roster[],
    not boxscore.players. Missing statistics remain None.
    """
    boxscore = summary_data.get("boxscore") or {}
    player_teams = boxscore.get("players") or []
    if isinstance(player_teams, dict):
        player_teams = player_teams.get("teams") or []
    roster_blocks = summary_data.get("rosters") or []
    roster = _roster_index(summary_data, str(home_team_id or ""))
    result: Dict[str, Dict[str, Any]] = {}

    def add_record(
        athlete: Dict[str, Any],
        row: Dict[str, Any],
        team_id: str,
        team_side: str,
        team_name: Optional[str],
        category_name: str = "general",
        keys: Optional[List[str]] = None,
    ) -> Optional[str]:
        athlete_id = str(athlete.get("id") or row.get("athleteId") or "").strip()
        player_name = (
            athlete.get("displayName") or athlete.get("fullName")
            or athlete.get("shortName") or row.get("displayName") or row.get("name")
        )
        if not athlete_id and not player_name:
            return None
        row_stats = _row_stats(row, keys or [])
        stable_id = athlete_id or f"{team_id}:{str(player_name).strip().lower()}"
        record = result.setdefault(stable_id, {
            "athlete_id": athlete_id or None,
            "name": str(player_name or "").strip(),
            "team_id": team_id or None,
            "team": team_name,
            "team_side": team_side,
            "position": None,
            "jersey": None,
            "starter": None,
            "raw_stats": {},
            "categories": [],
            "source": "ESPN_summary_rosters",
        })
        if row_stats:
            record["raw_stats"].update(row_stats)
        if category_name not in record["categories"]:
            record["categories"].append(str(category_name))
        return stable_id

    # Consume the traditional boxscore.players layout when a provider returns it.
    for team_block in player_teams if isinstance(player_teams, list) else []:
        team = team_block.get("team") or {}
        team_id = str(team.get("id") or team_block.get("teamId") or "").strip()
        is_home = (
            team_id == str(home_team_id)
            if team_id and home_team_id
            else team_block.get("homeAway") == "home"
        )
        team_side = "home" if is_home else "away"
        team_name = team.get("displayName") or team.get("name") or team_block.get("displayName")
        for category in team_block.get("statistics") or []:
            if not isinstance(category, dict):
                continue
            keys = _category_keys(category)
            category_name = (
                category.get("name") or category.get("displayName")
                or category.get("label") or "general"
            )
            for player_row in category.get("athletes") or category.get("players") or []:
                if isinstance(player_row, dict):
                    stable_id = add_record(
                        player_row.get("athlete") or player_row.get("player") or {},
                        player_row, team_id, team_side, team_name, str(category_name), keys,
                    )
                    if stable_id:
                        result[stable_id]["source"] = "ESPN_summary_boxscore.players"

    # ESPN soccer's standard layout: player rows and their stats live in rosters.
    form = boxscore.get("form") or []
    for index, roster_block in enumerate(roster_blocks if isinstance(roster_blocks, list) else []):
        team = roster_block.get("team") or {}
        if not team and index < len(form):
            team = (form[index] or {}).get("team") or {}
        team_id = str(team.get("id") or "").strip()
        home_away = roster_block.get("homeAway")
        is_home = (
            team_id == str(home_team_id)
            if team_id and home_team_id
            else home_away == "home" or (not home_away and index == 0)
        )
        team_side = "home" if is_home else "away"
        team_name = team.get("displayName") or team.get("name")
        for entry in roster_block.get("roster") or []:
            if not isinstance(entry, dict):
                continue
            athlete = entry.get("athlete") or {}
            sub_in = entry.get("subbedIn")
            sub_out = entry.get("subbedOut")
            in_did = bool(sub_in.get("didSub")) if isinstance(sub_in, dict) else bool(sub_in)
            out_did = bool(sub_out.get("didSub")) if isinstance(sub_out, dict) else bool(sub_out)
            appeared = bool(entry.get("starter")) or in_did or out_did
            row_stats = _row_stats(entry, entry.get("keys") or entry.get("statNames") or [])
            minutes = _roster_minutes(entry)
            if not (athlete.get("id") or athlete.get("displayName") or athlete.get("fullName")):
                continue
            # ESPN may include unused substitutes with an all-zero stats array.
            # Do not archive them as match performers unless they actually appeared.
            if not appeared and not (minutes is not None and minutes > 0):
                continue
            stable_id = add_record(
                athlete, entry, team_id, team_side, team_name,
                "roster_match_stats", entry.get("keys") or entry.get("statNames") or [],
            )
            if stable_id is None:
                continue
            record = result[stable_id]
            position = entry.get("position") or athlete.get("position") or {}
            if isinstance(position, dict):
                position = position.get("abbreviation") or position.get("displayName") or position.get("name")
            record["position"] = position or record.get("position")
            record["jersey"] = athlete.get("jersey") or entry.get("jersey") or record.get("jersey")
            record["starter"] = bool(entry.get("starter"))
            record["team_id"] = team_id or record.get("team_id")
            record["team_side"] = team_side
            record["team"] = team_name or record.get("team")
            if minutes is not None and not any(
                _number(record["raw_stats"].get(key)) is not None
                for key in ("minutes", "minutesplayed", "mins", "min")
            ):
                record["raw_stats"]["minutes"] = minutes

    for record in result.values():
        roster_data = roster.get(str(record.get("athlete_id") or ""), {})
        record["position"] = record.get("position") or roster_data.get("position")
        record["jersey"] = record.get("jersey") or roster_data.get("jersey")
        if record.get("starter") is None:
            record["starter"] = roster_data.get("starter")
        if roster_data.get("team_id"):
            record["team_id"] = roster_data["team_id"]
            record["team_side"] = roster_data["team_side"]

        canonical: Dict[str, Optional[float]] = {}
        for field, aliases in _FIELD_ALIASES.items():
            found = None
            for alias in aliases:
                alias_key = _key(alias)
                if alias_key in record["raw_stats"]:
                    found = _number(record["raw_stats"][alias_key])
                    break
            canonical[field] = found
        record["metrics"] = canonical
        record["observed_fields"] = [name for name, value in canonical.items() if value is not None]
        record["stat_field_count"] = len(record["observed_fields"])
        record["data_quality"] = "observed" if record["stat_field_count"] >= 4 else "partial"

    return result

def _profile_score(rate: Optional[float], reference: float) -> Optional[float]:
    if rate is None:
        return None
    return max(0.48, min(1.42, 0.72 + 0.28 * (float(rate) / max(0.05, reference))))


def build_archived_player_profiles(
    archive_rows: List[Dict[str, Any]],
    target_match_date: Any,
) -> Dict[str, Dict[str, Any]]:
    """Build leakage-safe player ability profiles from prior archived matches.

    Only completed matches strictly before target_match_date are considered.
    Per-match values are accumulated over observed minutes; missing metrics are
    excluded rather than interpreted as zero. The result is keyed by normalized
    player name so the existing lineup/substitution engine can consume it.
    """
    from datetime import datetime, timezone

    def parse_date(value: Any) -> Optional[datetime]:
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc)
        except (TypeError, ValueError):
            return None

    target = parse_date(target_match_date)
    if target is None:
        return {}

    metric_names = (
        "goals", "assists", "shots", "shots_on_target", "key_passes",
        "tackles", "interceptions", "clearances", "blocked_shots",
        "progressive_passes", "progressive_carries", "successful_dribbles",
        "passes_completed", "saves", "save_percentage", "clean_sheets",
        "goals_against",
    )
    totals: Dict[str, Dict[str, Any]] = {}

    for match in archive_rows or []:
        match_date = parse_date(match.get("match_date"))
        if match_date is None or match_date >= target:
            continue
        feature_data = match.get("feature_data") or {}
        performances = feature_data.get("player_performances") or {}
        records = performances.values() if isinstance(performances, dict) else performances
        for record in records:
            if not isinstance(record, dict):
                continue
            name = str(record.get("name") or "").strip()
            key = re.sub(r"[^a-z0-9]+", "", name.casefold())
            metrics = record.get("metrics") or {}
            try:
                minutes = float(metrics.get("minutes"))
            except (TypeError, ValueError):
                continue
            if not key or minutes <= 0 or not math.isfinite(minutes):
                continue
            bucket = totals.setdefault(key, {
                "name": name, "position": record.get("position"),
                "minutes": 0.0, "matches": 0, "sums": {}, "metric_minutes": {},
                "save_pct_weighted": 0.0, "save_pct_minutes": 0.0,
            })
            bucket["minutes"] += minutes
            bucket["matches"] += 1
            if not bucket.get("position") and record.get("position"):
                bucket["position"] = record.get("position")
            for metric in metric_names:
                raw = metrics.get(metric)
                if raw is None:
                    continue
                try:
                    value = float(raw)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(value):
                    continue
                if metric == "save_percentage":
                    bucket["save_pct_weighted"] += value * minutes
                    bucket["save_pct_minutes"] += minutes
                else:
                    bucket["sums"][metric] = bucket["sums"].get(metric, 0.0) + value
                    bucket["metric_minutes"][metric] = bucket["metric_minutes"].get(metric, 0.0) + minutes

    profiles: Dict[str, Dict[str, Any]] = {}
    for key, bucket in totals.items():
        minutes = float(bucket["minutes"])
        rates: Dict[str, Optional[float]] = {}
        for metric in metric_names:
            if metric == "save_percentage":
                denominator = float(bucket["save_pct_minutes"])
                rates[metric] = bucket["save_pct_weighted"] / denominator if denominator > 0 else None
            else:
                denominator = float(bucket["metric_minutes"].get(metric) or 0.0)
                rates[metric] = (
                    float(bucket["sums"].get(metric) or 0.0) * 90.0 / denominator
                    if denominator > 0 else None
                )

        def weighted(parts: List[Tuple[Optional[float], float, float]]) -> Optional[float]:
            usable = [(value, weight, reference) for value, weight, reference in parts if value is not None]
            if not usable:
                return None
            total_weight = sum(weight for _, weight, _ in usable)
            return sum((_profile_score(value, reference) or 0.72) * weight
                       for value, weight, reference in usable) / total_weight

        goals, assists = rates["goals"], rates["assists"]
        shots, sot = rates["shots"], rates["shots_on_target"]
        key_passes = rates["key_passes"]
        tackles, interceptions = rates["tackles"], rates["interceptions"]
        clearances, blocks = rates["clearances"], rates["blocked_shots"]
        prog_passes, prog_carries = rates["progressive_passes"], rates["progressive_carries"]
        dribbles, passes = rates["successful_dribbles"], rates["passes_completed"]
        saves, save_pct = rates["saves"], rates["save_percentage"]
        clean_sheets, goals_against = rates["clean_sheets"], rates["goals_against"]

        attack = weighted([
            (goals, 0.34, 0.35), (shots, 0.28, 2.8),
            (sot, 0.20, 1.0), (assists, 0.18, 0.20),
        ])
        creation = weighted([
            (assists, 0.28, 0.20), (key_passes, 0.42, 1.25),
            (prog_passes, 0.18, 4.0), (dribbles, 0.12, 1.2),
        ])
        defense = weighted([
            (tackles, 0.28, 1.7), (interceptions, 0.25, 1.0),
            (clearances, 0.30, 2.5), (blocks, 0.17, 0.45),
        ])
        progression = weighted([
            (prog_passes, 0.36, 4.0), (prog_carries, 0.28, 1.5),
            (dribbles, 0.20, 1.2), (passes, 0.16, 42.0),
        ])
        conversion = (
            max(0.0, min(0.65, goals / max(0.08, shots)))
            if goals is not None and shots is not None else None
        )
        finishing = weighted([
            (goals, 0.50, 0.35), (sot, 0.25, 1.0),
            (conversion, 0.25, 0.12),
        ])
        save_rate = save_pct / 100.0 if save_pct is not None and save_pct > 1.0 else save_pct
        goalkeeping = weighted([
            (saves, 0.40, 3.0), (save_rate, 0.35, 0.70),
            (clean_sheets, 0.15, 0.30),
            (None if goals_against is None else max(0.0, 1.0 - goals_against), 0.10, 0.50),
        ])
        available = [value for value in rates.values() if value is not None]
        if len(available) < 3:
            continue
        reliability = max(0.05, min(0.82, minutes / (minutes + 900.0)))
        profiles[key] = {
            "attack": attack, "creation": creation, "defense": defense,
            "progression": progression, "finishing": finishing,
            "goalkeeping": goalkeeping, "reliability": reliability,
            "minutes": minutes, "appearances": float(bucket["matches"]),
            "matches": bucket["matches"], "source": "dfis_archived_match_performances",
            "stat_fields": len(available), "position": bucket.get("position"),
        }
    return profiles
