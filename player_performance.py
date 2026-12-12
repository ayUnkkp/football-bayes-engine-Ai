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
    "key_passes": ("keypasses", "chancescreated", "keypassesmade"),
    "tackles": ("totaltackles", "tackles", "wontackles", "tackleswon", "duelswon", "effectivetackles", "tkl"),
    "interceptions": ("interceptions", "totalinterceptions", "int"),
    "clearances": ("clearances", "totalclearances", "effectiveclearance", "clr"),
    "blocked_shots": ("blockedshots", "blocks", "shotsblocked", "blk"),
    "progressive_passes": ("progressivepasses",),
    "progressive_carries": ("progressivecarries",),
    "successful_dribbles": ("successfuldribbles", "dribblescompleted"),
    "passes_completed": ("passescompleted", "accuratepasses", "successfulpasses"),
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
    """Read ESPN player stats across flat, keyed, and nested category layouts."""
    result: Dict[str, Any] = {}

    def add_named_value(item: Dict[str, Any]) -> bool:
        name = (
            item.get("name") or item.get("displayName") or item.get("key")
            or item.get("abbreviation") or item.get("label")
        )
        value = item.get("value")
        if value is None:
            value = item.get("displayValue")
        if name is not None and value is not None:
            result[_key(name)] = value
            return True
        return False

    def walk(node: Any, inherited_keys: Optional[List[str]] = None) -> None:
        if isinstance(node, dict):
            add_named_value(node)
            node_keys = node.get("keys") or node.get("names") or node.get("labels")
            if not isinstance(node_keys, list):
                node_keys = inherited_keys or []
            metadata_keys = {
                "name", "displayname", "key", "abbreviation", "label",
                "value", "displayvalue", "keys", "names", "labels",
            }
            for name, value in node.items():
                if _key(name) not in metadata_keys and isinstance(value, (str, int, float)):
                    if str(value).strip() not in ("", "--", "-"):
                        result[_key(name)] = value
            for field in ("stats", "statistics", "values"):
                child = node.get(field)
                if isinstance(child, dict):
                    for name, value in child.items():
                        if isinstance(value, (str, int, float)):
                            result[_key(name)] = value
                        else:
                            walk(value, node_keys)
                elif isinstance(child, list):
                    if child and all(not isinstance(value, (dict, list)) for value in child):
                        for name, value in zip(node_keys, child):
                            if name and value is not None and str(value).strip() not in ("", "--", "-"):
                                result[_key(name)] = value
                    else:
                        for value in child:
                            walk(value, node_keys)
            # ESPN occasionally nests categories under a player row.
            for field in ("categories", "splits", "items"):
                child = node.get(field)
                if isinstance(child, (dict, list)):
                    walk(child, node_keys)
        elif isinstance(node, list):
            if node and all(isinstance(item, dict) for item in node):
                for item in node:
                    walk(item, inherited_keys)
            elif inherited_keys:
                for name, value in zip(inherited_keys, node):
                    if name and value is not None and str(value).strip() not in ("", "--", "-"):
                        result[_key(name)] = value

    # Preserve the standard ESPN flat layouts and additionally inspect nested
    # categories. Do not treat absent metrics as zero.
    for field in ("stats", "statistics"):
        if field in row:
            walk(row[field], keys or row.get("keys") or row.get("statNames") or [])
    for field in ("categories", "splits"):
        if field in row:
            walk(row[field], keys)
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
    """Build leakage-safe, time-aware player profiles from prior match archives.

    Long-term ability uses a 180-day half-life; recent form uses a 45-day
    half-life and is blended conservatively according to its own sample size.
    Starts and substitute appearances are tracked separately. Missing metrics
    remain missing, and only matches strictly before the target kickoff count.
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
        age_days = max(0.0, (target - match_date).total_seconds() / 86400.0)
        long_weight = math.pow(0.5, age_days / 180.0)
        recent_weight = math.pow(0.5, age_days / 45.0)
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
                "athlete_id": record.get("athlete_id"),
                "raw_minutes": 0.0, "weighted_minutes": 0.0, "recent_weighted_minutes": 0.0,
                "appearances": 0, "starts": 0, "sub_appearances": 0,
                "sums": {}, "metric_minutes": {},
                "recent_sums": {}, "recent_metric_minutes": {},
                "save_pct_weighted": 0.0, "save_pct_minutes": 0.0,
                "recent_save_pct_weighted": 0.0, "recent_save_pct_minutes": 0.0,
            })
            bucket["raw_minutes"] += minutes
            bucket["weighted_minutes"] += minutes * long_weight
            bucket["recent_weighted_minutes"] += minutes * recent_weight
            bucket["appearances"] += 1
            if record.get("starter") is True:
                bucket["starts"] += 1
            elif record.get("starter") is False:
                bucket["sub_appearances"] += 1
            if not bucket.get("position") and record.get("position"):
                bucket["position"] = record.get("position")
            if not bucket.get("athlete_id") and record.get("athlete_id"):
                bucket["athlete_id"] = record.get("athlete_id")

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
                    bucket["save_pct_weighted"] += value * minutes * long_weight
                    bucket["save_pct_minutes"] += minutes * long_weight
                    bucket["recent_save_pct_weighted"] += value * minutes * recent_weight
                    bucket["recent_save_pct_minutes"] += minutes * recent_weight
                else:
                    bucket["sums"][metric] = bucket["sums"].get(metric, 0.0) + value * long_weight
                    bucket["metric_minutes"][metric] = bucket["metric_minutes"].get(metric, 0.0) + minutes * long_weight
                    bucket["recent_sums"][metric] = bucket["recent_sums"].get(metric, 0.0) + value * recent_weight
                    bucket["recent_metric_minutes"][metric] = bucket["recent_metric_minutes"].get(metric, 0.0) + minutes * recent_weight

    profiles: Dict[str, Dict[str, Any]] = {}
    for key, bucket in totals.items():
        def make_rates(recent: bool = False) -> Dict[str, Optional[float]]:
            sums = bucket["recent_sums"] if recent else bucket["sums"]
            metric_minutes = bucket["recent_metric_minutes"] if recent else bucket["metric_minutes"]
            save_weighted = bucket["recent_save_pct_weighted"] if recent else bucket["save_pct_weighted"]
            save_minutes = bucket["recent_save_pct_minutes"] if recent else bucket["save_pct_minutes"]
            rates: Dict[str, Optional[float]] = {}
            for metric in metric_names:
                if metric == "save_percentage":
                    rates[metric] = save_weighted / save_minutes if save_minutes > 0 else None
                else:
                    denominator = float(metric_minutes.get(metric) or 0.0)
                    rates[metric] = (
                        float(sums.get(metric) or 0.0) * 90.0 / denominator
                        if denominator > 0 else None
                    )
            return rates

        def compose(rates: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
            pos = str(bucket.get("position") or "").upper().replace(" ", "")
            # ESPN position abbreviations vary by competition and roster feed
            # (e.g. CF-R, CF-L, CD-R, CM-L). Classify by positional family,
            # not by a tiny exact-code allowlist.
            is_goalkeeper = pos in ("G", "GK", "GOALKEEPER")
            is_forward = (
                pos in ("F", "ST", "CF", "FW", "LW", "RW", "RF", "LF", "SS")
                or pos.startswith(("ST-", "CF-", "FW-", "LW-", "RW-", "RF-", "LF-", "SS-"))
            )
            is_attacking_midfielder = (
                pos in ("AM", "CAM", "LAM", "RAM")
                or pos.startswith(("AM-", "CAM-", "LAM-", "RAM-"))
            )
            is_defensive_midfielder = (
                pos in ("DM", "CDM", "LDM", "RDM")
                or pos.startswith(("DM-", "CDM-", "LDM-", "RDM-"))
            )
            is_defender = (
                pos in ("CB", "DF", "LB", "RB", "LWB", "RWB", "D", "WB")
                or pos.startswith(("CB-", "CD-", "LB-", "RB-", "LWB-", "RWB-", "DF-"))
            )
            if is_goalkeeper:
                refs = {"goals": 0.02, "shots": 0.05, "shots_on_target": 0.02,
                        "assists": 0.02, "key_passes": 0.05, "tackles": 0.05,
                        "interceptions": 0.05, "clearances": 0.1,
                        "progressive_passes": 0.1, "progressive_carries": 0.05,
                        "successful_dribbles": 0.02, "passes_completed": 20.0}
            elif is_forward:
                refs = {"goals": 0.42, "shots": 3.2, "shots_on_target": 1.25,
                        "assists": 0.20, "key_passes": 0.95, "tackles": 0.9,
                        "interceptions": 0.55, "clearances": 0.8,
                        "progressive_passes": 3.5, "progressive_carries": 1.5,
                        "successful_dribbles": 1.35, "passes_completed": 25.0}
            elif is_attacking_midfielder:
                refs = {"goals": 0.27, "shots": 2.2, "shots_on_target": 0.75,
                        "assists": 0.22, "key_passes": 1.8, "tackles": 1.35,
                        "interceptions": 0.8, "clearances": 1.5,
                        "progressive_passes": 5.2, "progressive_carries": 1.9,
                        "successful_dribbles": 1.45, "passes_completed": 42.0}
            elif is_defensive_midfielder:
                refs = {"goals": 0.10, "shots": 1.0, "shots_on_target": 0.3,
                        "assists": 0.12, "key_passes": 0.9, "tackles": 2.2,
                        "interceptions": 1.5, "clearances": 2.3,
                        "progressive_passes": 5.2, "progressive_carries": 1.0,
                        "successful_dribbles": 0.75, "passes_completed": 55.0}
            elif is_defender:
                refs = {"goals": 0.08, "shots": 0.9, "shots_on_target": 0.3,
                        "assists": 0.10, "key_passes": 0.65, "tackles": 2.0,
                        "interceptions": 1.25, "clearances": 3.6,
                        "progressive_passes": 4.5, "progressive_carries": 1.0,
                        "successful_dribbles": 0.7, "passes_completed": 48.0}
            else:
                refs = {"goals": 0.20, "shots": 1.9, "shots_on_target": 0.65,
                        "assists": 0.16, "key_passes": 1.35, "tackles": 1.65,
                        "interceptions": 0.95, "clearances": 2.0,
                        "progressive_passes": 5.0, "progressive_carries": 1.6,
                        "successful_dribbles": 1.1, "passes_completed": 48.0}

            def weighted(
                parts: List[Tuple[Optional[float], float, float]],
                min_observed: int = 1,
            ) -> Optional[float]:
                usable = [(value, weight, reference) for value, weight, reference in parts if value is not None]
                # Do not let one sparse statistic stand in for an entire skill
                # dimension (e.g. assists alone are not a creativity model).
                if len(usable) < min_observed:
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
                (goals, 0.34, refs["goals"]), (shots, 0.28, refs["shots"]),
                (sot, 0.20, refs["shots_on_target"]), (assists, 0.18, refs["assists"]),
            ])
            creation = weighted([
                (assists, 0.28, refs["assists"]), (key_passes, 0.42, refs["key_passes"]),
                (prog_passes, 0.18, refs["progressive_passes"]),
                (dribbles, 0.12, refs["successful_dribbles"]),
            ], min_observed=2)
            defense = weighted([
                (tackles, 0.28, refs["tackles"]), (interceptions, 0.25, refs["interceptions"]),
                (clearances, 0.30, refs["clearances"]), (blocks, 0.17, 0.45),
            ], min_observed=2)
            progression = weighted([
                (prog_passes, 0.36, refs["progressive_passes"]),
                (prog_carries, 0.28, refs["progressive_carries"]),
                (dribbles, 0.20, refs["successful_dribbles"]),
                (passes, 0.16, refs["passes_completed"]),
            ], min_observed=2)
            conversion = max(0.0, min(0.65, goals / max(0.08, shots))) if goals is not None and shots is not None else None
            finishing = weighted([
                (goals, 0.50, refs["goals"]), (sot, 0.25, refs["shots_on_target"]),
                (conversion, 0.25, 0.12),
            ], min_observed=2)
            save_rate = save_pct / 100.0 if save_pct is not None and save_pct > 1.0 else save_pct
            goalkeeping = weighted([
                (saves, 0.40, 3.0), (save_rate, 0.35, 0.70),
                (clean_sheets, 0.15, 0.30),
                (None if goals_against is None else max(0.0, 1.0 - goals_against), 0.10, 0.50),
            ], min_observed=2)
            return {"attack": attack, "creation": creation, "defense": defense,
                    "progression": progression, "finishing": finishing,
                    "goalkeeping": goalkeeping}

        long_rates = make_rates(False)
        recent_rates = make_rates(True)
        long_scores = compose(long_rates)
        recent_scores = compose(recent_rates)
        long_minutes = float(bucket["weighted_minutes"])
        recent_minutes = float(bucket["recent_weighted_minutes"])
        long_reliability = max(0.05, min(0.82, long_minutes / (long_minutes + 900.0)))
        recent_reliability = max(0.0, min(0.55, recent_minutes / (recent_minutes + 900.0)))
        blended: Dict[str, Optional[float]] = {}
        for dimension, long_score in long_scores.items():
            recent_score = recent_scores.get(dimension)
            if long_score is None:
                blended[dimension] = recent_score
            elif recent_score is None:
                blended[dimension] = long_score
            else:
                blended[dimension] = round(
                    long_score + 0.30 * recent_reliability * (recent_score - long_score), 5
                )
        available = [value for value in long_rates.values() if value is not None]
        if len(available) < 3:
            continue
        profiles[key] = {
            **blended,
            "long_term": long_scores,
            "recent_form": recent_scores,
            "long_term_rates_per90": long_rates,
            "recent_rates_per90": recent_rates,
            "reliability": long_reliability,
            "recent_reliability": recent_reliability,
            "minutes": round(float(bucket["raw_minutes"]), 2),
            "effective_weighted_minutes": round(long_minutes, 2),
            "recent_weighted_minutes": round(recent_minutes, 2),
            "appearances": float(bucket["appearances"]),
            "matches": bucket["appearances"],
            "starts": bucket["starts"],
            "sub_appearances": bucket["sub_appearances"],
            "athlete_id": bucket.get("athlete_id"),
            "source": "dfis_archived_match_performances",
            "profile_version": "v3_role_time_decay_sparse_safe",
            "stat_fields": len(available),
            "position": bucket.get("position"),
            "profile_method": {
                "long_term_half_life_days": 180,
                "recent_form_half_life_days": 45,
                "recent_blend_cap": 0.30,
                "opponent_adjustment": "not_applied_without_reliable_match_level_opponent_features",
                "dimension_min_observed_metrics": 2,
            },
        }
    return profiles
