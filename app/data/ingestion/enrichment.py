"""Attach API-Football-only detail to fixtures already established by ESPN."""

from __future__ import annotations

import math
from datetime import timedelta
from typing import Any, Mapping

from app.data.normalization.fixtures import NormalizedFixture
from app.data.normalization.teams import normalize_team_name


def find_espn_match(db: Any, fixture: NormalizedFixture) -> str | None:
    """Return an ESPN-backed canonical match ID only on a strict identity match."""
    competitions = db.table("competitions").select("competition_id,canonical_name").limit(1000).execute().data or []
    competition_names = {str(row["competition_id"]): row.get("canonical_name") for row in competitions}
    matching_competitions = {
        key for key, name in competition_names.items()
        if _same_competition(str(name or ""), fixture.competition_name)
    }
    if not matching_competitions:
        return None

    teams = db.table("teams").select("team_id,canonical_name").limit(2000).execute().data or []
    team_names = {str(row["team_id"]): normalize_team_name(str(row["canonical_name"])) for row in teams}
    wanted_home, wanted_away = normalize_team_name(fixture.home_team_name), normalize_team_name(fixture.away_team_name)
    matches = db.table("matches").select("match_id,competition_id,kickoff_at,home_team_id,away_team_id").limit(2000).execute().data or []
    espn_sources = db.table("match_sources").select("match_id,provider").eq("provider", "espn").limit(2000).execute().data or []
    espn_ids = {str(row["match_id"]) for row in espn_sources}

    candidates: list[tuple[float, str]] = []
    for row in matches:
        match_id = str(row.get("match_id", ""))
        if match_id not in espn_ids or str(row.get("competition_id")) not in matching_competitions:
            continue
        if team_names.get(str(row.get("home_team_id"))) != wanted_home or team_names.get(str(row.get("away_team_id"))) != wanted_away:
            continue
        try:
            delta = abs((fixture.kickoff_at - _parse_datetime(str(row["kickoff_at"]))).total_seconds())
        except (KeyError, ValueError):
            continue
        if delta <= timedelta(hours=12).total_seconds():
            candidates.append((delta, match_id))
    candidates.sort()
    # Ambiguous duplicates are safer to skip than to attach data to the wrong game.
    if not candidates or (len(candidates) > 1 and candidates[0][0] == candidates[1][0]):
        return None
    return candidates[0][1]


def get_espn_provider_match_id(db: Any, match_id: str) -> str | None:
    rows = (
        db.table("match_sources")
        .select("provider_match_id")
        .eq("match_id", match_id)
        .eq("provider", "espn")
        .limit(1)
        .execute()
        .data
        or []
    )
    return str(rows[0]["provider_match_id"]) if rows and rows[0].get("provider_match_id") else None


def extract_espn_match_data(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize the ESPN fields actually present in a match summary.

    ESPN team statistics and its roster player statistics are stored as-is by
    field name. Leaderboard-only player xG is deliberately not treated as team xG.
    """
    values: dict[str, Any] = {}
    team_statistics: dict[str, dict[str, Any]] = {}
    for side in summary.get("boxscore", {}).get("teams", []) or []:
        side_name = str(side.get("homeAway") or "").casefold()
        if side_name not in {"home", "away"}:
            continue
        normalized: dict[str, Any] = {}
        for item in side.get("statistics", []) or []:
            name = str(item.get("name") or "").strip()
            number = _number(item.get("displayValue", item.get("value")))
            if name and number is not None:
                normalized[name] = number
        if normalized:
            team_statistics[side_name] = normalized
    if team_statistics:
        values["team_statistics"] = team_statistics

    player_statistics: dict[str, list[dict[str, Any]]] = {"home": [], "away": []}
    player_ratings: list[dict[str, Any]] = []
    for side in summary.get("rosters", []) or []:
        side_name = str(side.get("homeAway") or "").casefold()
        if side_name not in player_statistics:
            continue
        for entry in side.get("roster", []) or []:
            athlete = entry.get("athlete") or {}
            stats: dict[str, Any] = {}
            for item in entry.get("stats", []) or []:
                name = str(item.get("name") or "").strip()
                number = _number(item.get("value", item.get("displayValue")))
                if name and number is not None:
                    stats[name] = number
            if not stats:
                continue
            player = {
                "player_id": athlete.get("id"),
                "name": athlete.get("displayName") or athlete.get("fullName"),
                "statistics": stats,
            }
            player_statistics[side_name].append(player)
            rating = next((value for name, value in stats.items() if name.casefold() in {"rating", "playerrating"}), None)
            if rating is not None:
                player_ratings.append({**player, "rating": rating})
    if any(player_statistics.values()):
        values["player_statistics"] = player_statistics
    if player_ratings:
        values["player_ratings"] = player_ratings

    # Only team-level xG qualifies here. ESPN leaderboards can show an
    # individual attacker's xG, which is not the team's aggregate xG.
    for side, stats in team_statistics.items():
        xg = next((value for name, value in stats.items() if _is_xg(name)), None)
        if xg is not None:
            values[f"xg_{side}"] = xg
    return values


def persist_espn_match_data(db: Any, *, match_id: str, event_id: str, summary: Mapping[str, Any]) -> dict[str, Any]:
    values = extract_espn_match_data(summary)
    if values:
        db.table("dfis_match_enrichments").upsert({
            "match_id": match_id,
            "provider": "espn",
            "provider_match_id": str(event_id),
            "data": values,
            "field_provenance": {name: {"provider": "espn", "provider_match_id": str(event_id)} for name in values},
        }, on_conflict="match_id,provider").execute()
    return values


def persist_supplemental_data(
    db: Any,
    *,
    match_id: str,
    api_fixture_id: str,
    stats: list[Mapping[str, Any]],
    players: list[Mapping[str, Any]],
    raw_home_team: str,
    raw_away_team: str,
    raw_competition_name: str,
    missing_fields: set[str] | None = None,
) -> bool:
    """Persist only supplemental fields with source-level provenance."""
    home_xg = away_xg = None
    for index, side in enumerate(stats):
        values = side.get("statistics") or []
        xg = next((item.get("value") for item in values if _is_xg(item.get("type"))), None)
        parsed = _number(xg)
        raw_team_name = str((side.get("team") or {}).get("name") or "")
        team_name = normalize_team_name(raw_team_name) if raw_team_name.strip() else ""
        if team_name and team_name == normalize_team_name(raw_home_team):
            home_xg = parsed
        elif team_name and team_name == normalize_team_name(raw_away_team):
            away_xg = parsed
        elif index == 0:
            home_xg = parsed
        elif index == 1:
            away_xg = parsed

    player_ratings = []
    for side in players:
        team = side.get("team") or {}
        for item in side.get("players") or []:
            player = item.get("player") or {}
            for stat in item.get("statistics") or []:
                rating = _number(stat.get("games", {}).get("rating"))
                if rating is not None:
                    player_ratings.append({
                        "player_id": player.get("id"), "name": player.get("name"),
                        "team": team.get("name"), "rating": rating,
                    })

    values: dict[str, Any] = {}
    provenance: dict[str, Any] = {}
    wanted = missing_fields if missing_fields is not None else {"xg_home", "xg_away", "player_ratings"}
    if home_xg is not None and "xg_home" in wanted:
        values["xg_home"] = home_xg
        provenance["xg_home"] = {"provider": "api_football", "provider_fixture_id": api_fixture_id}
    if away_xg is not None and "xg_away" in wanted:
        values["xg_away"] = away_xg
        provenance["xg_away"] = {"provider": "api_football", "provider_fixture_id": api_fixture_id}
    if player_ratings and "player_ratings" in wanted:
        values["player_ratings"] = player_ratings
        provenance["player_ratings"] = {"provider": "api_football", "provider_fixture_id": api_fixture_id}
    if not values:
        return False
    existing_rows = (
        db.table("dfis_match_enrichments")
        .select("data,field_provenance")
        .eq("match_id", match_id)
        .eq("provider", "api_football")
        .limit(1)
        .execute()
        .data
        or []
    )
    existing = existing_rows[0] if existing_rows else {}
    values = {**(existing.get("data") or {}), **values}
    provenance = {**(existing.get("field_provenance") or {}), **provenance}
    db.table("dfis_match_enrichments").upsert({
        "match_id": match_id, "provider": "api_football",
        "provider_match_id": api_fixture_id,
        "data": values, "field_provenance": provenance,
    }, on_conflict="match_id,provider").execute()
    db.table("match_sources").upsert({
        "match_id": match_id, "provider": "api_football",
        "provider_match_id": api_fixture_id,
        "raw_competition_name": raw_competition_name,
        "raw_home_team": raw_home_team, "raw_away_team": raw_away_team,
    }, on_conflict="provider,provider_match_id").execute()
    from app.data.ingestion.team_match_facts import persist_api_football_xg

    persist_api_football_xg(
        db, match_id=match_id, api_fixture_id=api_fixture_id,
        home_xg=values.get("xg_home"), away_xg=values.get("xg_away"),
    )
    return True


def _same_competition(left: str, right: str) -> bool:
    return normalize_team_name(left) == normalize_team_name(right)


def _parse_datetime(value: str):
    from datetime import datetime
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _is_xg(value: Any) -> bool:
    normalized = "".join(character for character in str(value or "").casefold() if character.isalnum())
    return normalized in {"expectedgoals", "xg"}


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) and result >= 0 else None
