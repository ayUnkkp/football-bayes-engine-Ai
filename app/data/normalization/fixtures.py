"""Map API-Football fixture payloads into provider-independent records."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

from app.domain.enums import CompetitionType, MatchStatus


LIVE_STATUSES = {"1H", "HT", "2H", "ET", "BT", "P", "SUSP", "INT", "LIVE"}
FINISHED_STATUSES = {"FT", "AET", "PEN"}
POSTPONED_STATUSES = {"PST", "TBD"}
CANCELLED_STATUSES = {"CANC", "ABD", "AWD", "WO"}


@dataclass(frozen=True, slots=True)
class NormalizedFixture:
    provider_match_id: str
    league_id: int | str
    competition_name: str
    competition_country: str | None
    season: str
    competition_type: CompetitionType
    kickoff_at: datetime
    status: MatchStatus
    home_team_name: str
    away_team_name: str
    home_team_country: str | None
    away_team_country: str | None
    home_score: int | None
    away_score: int | None


def normalize_api_football_fixture(payload: Mapping[str, Any]) -> NormalizedFixture:
    """Validate and normalize one API-Football /fixtures response record."""
    fixture = _required_mapping(payload, "fixture")
    league = _required_mapping(payload, "league")
    teams = _required_mapping(payload, "teams")
    home = _required_mapping(teams, "home")
    away = _required_mapping(teams, "away")
    goals = _required_mapping(payload, "goals")
    status_data = _required_mapping(fixture, "status")

    provider_id = fixture.get("id")
    kickoff_raw = fixture.get("date")
    league_id = league.get("id")
    league_name = league.get("name")
    season = league.get("season")
    home_name = home.get("name")
    away_name = away.get("name")
    status_code = status_data.get("short")

    if provider_id is None or not str(provider_id).strip():
        raise ValueError("fixture.id is required")
    if not isinstance(kickoff_raw, str):
        raise ValueError("fixture.date must be an ISO-8601 string")
    if isinstance(league_id, bool) or not isinstance(league_id, int) or league_id <= 0:
        raise ValueError("league.id must be a positive integer")
    if not isinstance(league_name, str) or not league_name.strip():
        raise ValueError("league.name is required")
    if season is None:
        raise ValueError("league.season is required")
    if not isinstance(home_name, str) or not home_name.strip():
        raise ValueError("teams.home.name is required")
    if not isinstance(away_name, str) or not away_name.strip():
        raise ValueError("teams.away.name is required")
    if not isinstance(status_code, str):
        raise ValueError("fixture.status.short is required")

    try:
        kickoff_at = datetime.fromisoformat(kickoff_raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("fixture.date must be a valid ISO-8601 datetime") from exc
    if kickoff_at.tzinfo is None or kickoff_at.utcoffset() is None:
        raise ValueError("fixture.date must include a timezone")
    kickoff_at = kickoff_at.astimezone(timezone.utc)

    normalized_status = _normalize_status(status_code)
    home_score = _optional_nonnegative_int(goals.get("home"), "goals.home")
    away_score = _optional_nonnegative_int(goals.get("away"), "goals.away")
    if (home_score is None) != (away_score is None):
        raise ValueError("home and away goals must both be set or both be null")
    if normalized_status == MatchStatus.FINISHED and home_score is None:
        raise ValueError("finished fixture must include both final scores")

    league_type = str(league.get("type") or "").casefold()
    competition_type = (
        CompetitionType.LEAGUE if "league" in league_type
        else CompetitionType.CUP if "cup" in league_type
        else CompetitionType.OTHER
    )
    return NormalizedFixture(
        provider_match_id=str(provider_id),
        league_id=league_id,
        competition_name=league_name.strip(),
        competition_country=_optional_text(league.get("country")),
        season=str(season),
        competition_type=competition_type,
        kickoff_at=kickoff_at,
        status=normalized_status,
        home_team_name=home_name.strip(),
        away_team_name=away_name.strip(),
        home_team_country=_optional_text(home.get("country")),
        away_team_country=_optional_text(away.get("country")),
        home_score=home_score,
        away_score=away_score,
    )


def normalize_espn_event(
    payload: Mapping[str, Any], *, league_slug: str, competition_name: str
) -> NormalizedFixture:
    """Map one ESPN soccer scoreboard event to the canonical fixture shape.

    ESPN's public scoreboard feed is undocumented. Keep this parser defensive and
    make the league-to-canonical-name mapping explicit in backend configuration.
    """
    event_id = payload.get("id")
    kickoff_raw = payload.get("date")
    season_data = payload.get("season") or {}
    season = season_data.get("year") if isinstance(season_data, Mapping) else None
    competitions = payload.get("competitions") or []
    competition = competitions[0] if competitions and isinstance(competitions[0], Mapping) else {}
    competitors = competition.get("competitors") or []
    status = competition.get("status") or payload.get("status") or {}
    status_type = status.get("type") or {}
    state = str(status_type.get("state") or "pre").casefold()
    description = str(status_type.get("description") or "").casefold()

    if event_id is None or not str(event_id).strip():
        raise ValueError("ESPN event id is required")
    if not isinstance(kickoff_raw, str):
        raise ValueError("ESPN event date is required")
    if isinstance(season, bool) or not isinstance(season, int) or season < 1900:
        raise ValueError("ESPN season year is required")
    if not isinstance(competitors, list) or len(competitors) < 2:
        raise ValueError("ESPN event must contain two competitors")
    by_side = {
        str(item.get("homeAway")): item
        for item in competitors
        if isinstance(item, Mapping)
    }
    home = (by_side.get("home") or {}).get("team") or {}
    away = (by_side.get("away") or {}).get("team") or {}
    home_name = home.get("displayName") or home.get("name")
    away_name = away.get("displayName") or away.get("name")
    if not isinstance(home_name, str) or not home_name.strip():
        raise ValueError("ESPN home team name is required")
    if not isinstance(away_name, str) or not away_name.strip():
        raise ValueError("ESPN away team name is required")

    try:
        kickoff_at = datetime.fromisoformat(kickoff_raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("ESPN event date must be ISO-8601") from exc
    if kickoff_at.tzinfo is None or kickoff_at.utcoffset() is None:
        raise ValueError("ESPN event date must include a timezone")

    if state == "in":
        normalized_status = MatchStatus.LIVE
    elif state == "post" or status_type.get("completed") is True:
        normalized_status = MatchStatus.FINISHED
    elif "postpon" in description or "delayed" in description:
        normalized_status = MatchStatus.POSTPONED
    elif "cancel" in description:
        normalized_status = MatchStatus.CANCELLED
    else:
        normalized_status = MatchStatus.SCHEDULED

    home_score = _espn_score(by_side.get("home", {}).get("score"), "home score")
    away_score = _espn_score(by_side.get("away", {}).get("score"), "away score")
    if normalized_status == MatchStatus.SCHEDULED:
        home_score = away_score = None
    if (home_score is None) != (away_score is None):
        home_score = away_score = None
    if normalized_status == MatchStatus.FINISHED and home_score is None:
        raise ValueError("finished ESPN event must include both scores")

    return NormalizedFixture(
        provider_match_id=str(event_id),
        league_id=league_slug,
        competition_name=competition_name,
        competition_country=None,
        season=str(season),
        competition_type=(
            CompetitionType.CUP
            if any(token in league_slug.casefold() for token in ("champions", "cup", "world"))
            else CompetitionType.LEAGUE
        ),
        kickoff_at=kickoff_at.astimezone(timezone.utc),
        status=normalized_status,
        home_team_name=home_name.strip(),
        away_team_name=away_name.strip(),
        home_team_country=None,
        away_team_country=None,
        home_score=home_score,
        away_score=away_score,
    )


def normalize_football_data_match(
    payload: Mapping[str, Any],
    *,
    competition_code: str,
    competition_name: str,
) -> NormalizedFixture:
    """Map a football-data.org v4 match to the canonical fixture shape."""
    match_id = payload.get("id")
    kickoff_raw = payload.get("utcDate")
    status_code = str(payload.get("status") or "").upper()
    competition = payload.get("competition")
    season_data = payload.get("season")
    home = payload.get("homeTeam")
    away = payload.get("awayTeam")
    score = payload.get("score")
    area = competition.get("area") if isinstance(competition, Mapping) else None
    full_time = score.get("fullTime") if isinstance(score, Mapping) else None

    if match_id is None or not str(match_id).strip():
        raise ValueError("football-data.org match id is required")
    if not isinstance(kickoff_raw, str):
        raise ValueError("football-data.org utcDate is required")
    if not isinstance(competition, Mapping) or not competition.get("id"):
        raise ValueError("football-data.org competition id is required")
    if not isinstance(season_data, Mapping):
        raise ValueError("football-data.org season is required")
    if not isinstance(home, Mapping) or not isinstance(home.get("name"), str):
        raise ValueError("football-data.org home team name is required")
    if not isinstance(away, Mapping) or not isinstance(away.get("name"), str):
        raise ValueError("football-data.org away team name is required")
    try:
        kickoff_at = datetime.fromisoformat(kickoff_raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("football-data.org utcDate must be ISO-8601") from exc
    if kickoff_at.tzinfo is None or kickoff_at.utcoffset() is None:
        raise ValueError("football-data.org utcDate must include a timezone")

    status_map = {
        "SCHEDULED": MatchStatus.SCHEDULED,
        "TIMED": MatchStatus.SCHEDULED,
        "IN_PLAY": MatchStatus.LIVE,
        "PAUSED": MatchStatus.LIVE,
        "FINISHED": MatchStatus.FINISHED,
        "AWARDED": MatchStatus.FINISHED,
        "POSTPONED": MatchStatus.POSTPONED,
        "SUSPENDED": MatchStatus.POSTPONED,
        "CANCELLED": MatchStatus.CANCELLED,
    }
    try:
        normalized_status = status_map[status_code]
    except KeyError as exc:
        raise ValueError(f"Unsupported football-data.org match status: {status_code}") from exc

    home_score = _optional_nonnegative_int(
        full_time.get("home") if isinstance(full_time, Mapping) else None,
        "score.fullTime.home",
    )
    away_score = _optional_nonnegative_int(
        full_time.get("away") if isinstance(full_time, Mapping) else None,
        "score.fullTime.away",
    )
    if (home_score is None) != (away_score is None):
        raise ValueError("football-data.org full-time scores must both be set or null")
    if normalized_status == MatchStatus.FINISHED and home_score is None:
        raise ValueError("finished football-data.org match must include final scores")

    start_date = season_data.get("startDate")
    season = str(start_date)[:4] if isinstance(start_date, str) else None
    if season is None or not season.isdigit():
        raise ValueError("football-data.org season.startDate is required")
    provider_competition_id = competition.get("id")
    if isinstance(provider_competition_id, bool) or not str(provider_competition_id).isdigit():
        raise ValueError("football-data.org competition id must be numeric")

    return NormalizedFixture(
        provider_match_id=str(match_id),
        league_id=int(provider_competition_id),
        competition_name=competition_name,
        competition_country=(
            str(area.get("name")).strip()
            if isinstance(area, Mapping) and area.get("name")
            else None
        ),
        season=season,
        competition_type=(
            CompetitionType.CUP if competition_code == "CL" else CompetitionType.LEAGUE
        ),
        kickoff_at=kickoff_at.astimezone(timezone.utc),
        status=normalized_status,
        home_team_name=home["name"].strip(),
        away_team_name=away["name"].strip(),
        home_team_country=None,
        away_team_country=None,
        home_score=home_score,
        away_score=away_score,
    )

def _required_mapping(value: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    result = value.get(key)
    if not isinstance(result, Mapping):
        raise ValueError(f"{key} must be an object")
    return result


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _espn_score(value: Any, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, str):
        if not value.strip().isdigit():
            raise ValueError(f"{field} must be a non-negative integer")
        value = int(value.strip())
    return _optional_nonnegative_int(value, field)


def _optional_nonnegative_int(value: Any, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a non-negative integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a non-negative integer") from exc
    if parsed < 0 or parsed != value:
        raise ValueError(f"{field} must be a non-negative integer")
    return parsed


def _normalize_status(code: str) -> MatchStatus:
    normalized = code.upper().strip()
    if normalized in LIVE_STATUSES:
        return MatchStatus.LIVE
    if normalized in FINISHED_STATUSES:
        return MatchStatus.FINISHED
    if normalized in POSTPONED_STATUSES:
        return MatchStatus.POSTPONED
    if normalized in CANCELLED_STATUSES:
        return MatchStatus.CANCELLED
    if normalized == "NS":
        return MatchStatus.SCHEDULED
    raise ValueError(f"Unsupported API-Football fixture status: {code}")
