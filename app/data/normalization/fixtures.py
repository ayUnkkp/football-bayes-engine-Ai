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
    league_id: int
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
