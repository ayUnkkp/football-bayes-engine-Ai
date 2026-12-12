"""Match-level ESPN soccer player performance extraction.

The summary boxscore is the source of truth for one match. Missing fields remain
None; this module never fills an absent statistic with zero or season aggregates.
"""
import math
import re
from typing import Any, Dict, List, Optional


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


def extract_player_match_performances(
    summary_data: Dict[str, Any], home_team_id: str
) -> Dict[str, Dict[str, Any]]:
    """Extract per-player, per-match boxscore rows from an ESPN summary payload."""
    boxscore = summary_data.get("boxscore") or {}
    player_teams = boxscore.get("players") or []
    if isinstance(player_teams, dict):
        player_teams = player_teams.get("teams") or []
    roster = _roster_index(summary_data, str(home_team_id or ""))
    result: Dict[str, Dict[str, Any]] = {}

    for team_block in player_teams:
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
            athlete_rows = category.get("athletes") or category.get("players") or []
            for player_row in athlete_rows:
                if not isinstance(player_row, dict):
                    continue
                athlete = player_row.get("athlete") or player_row.get("player") or {}
                athlete_id = str(athlete.get("id") or player_row.get("athleteId") or "").strip()
                player_name = (
                    athlete.get("displayName") or athlete.get("fullName")
                    or athlete.get("shortName") or player_row.get("displayName")
                    or player_row.get("name")
                )
                if not athlete_id and not player_name:
                    continue

                row_stats = _row_stats(player_row, keys)
                if not row_stats:
                    continue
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
                    "source": "ESPN_summary_boxscore.players",
                })
                record["raw_stats"].update(row_stats)
                if category_name not in record["categories"]:
                    record["categories"].append(str(category_name))

    for record in result.values():
        roster_data = roster.get(str(record.get("athlete_id") or ""), {})
        record["position"] = roster_data.get("position")
        record["jersey"] = roster_data.get("jersey")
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
