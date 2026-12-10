"""Normalize provider competition catalog entries and season coverage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from app.domain.enums import CompetitionType


@dataclass(frozen=True, slots=True)
class NormalizedCompetitionSeason:
    provider_competition_id: int
    competition_name: str
    competition_country: str | None
    season: str
    competition_type: CompetitionType
    data_tier: str
    coverage: dict[str, bool]
    raw_payload: dict[str, Any]


def normalize_api_football_competition(
    payload: Mapping[str, Any],
) -> list[NormalizedCompetitionSeason]:
    """Return one normalized catalog entry per provider season."""
    league = _mapping(payload, "league")
    country = _mapping(payload, "country")
    league_id = league.get("id")
    name = league.get("name")
    league_type = str(league.get("type") or "").casefold()
    seasons = payload.get("seasons")

    if isinstance(league_id, bool) or not isinstance(league_id, int) or league_id <= 0:
        raise ValueError("league.id must be a positive integer")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("league.name is required")
    if not isinstance(seasons, list):
        raise ValueError("seasons must be a list")

    competition_type = (
        CompetitionType.LEAGUE if "league" in league_type
        else CompetitionType.CUP if "cup" in league_type
        else CompetitionType.OTHER
    )
    normalized: list[NormalizedCompetitionSeason] = []
    for season_data in seasons:
        if not isinstance(season_data, Mapping):
            raise ValueError("each season must be an object")
        year = season_data.get("year")
        if isinstance(year, bool) or not isinstance(year, int) or year <= 0:
            raise ValueError("season.year must be a positive integer")
        coverage_data = season_data.get("coverage") or {}
        if not isinstance(coverage_data, Mapping):
            raise ValueError("season.coverage must be an object")
        fixtures = coverage_data.get("fixtures") or {}
        if not isinstance(fixtures, Mapping):
            raise ValueError("season.coverage.fixtures must be an object")
        coverage = {
            "events": fixtures.get("events") is True,
            "lineups": fixtures.get("lineups") is True,
            "statistics_fixtures": fixtures.get("statistics_fixtures") is True,
            "statistics_players": fixtures.get("statistics_players") is True,
            "standings": coverage_data.get("standings") is True,
            "players": coverage_data.get("players") is True,
            "injuries": coverage_data.get("injuries") is True,
            "odds": coverage_data.get("odds") is True,
        }
        tier = _data_tier(coverage)
        normalized.append(
            NormalizedCompetitionSeason(
                provider_competition_id=league_id,
                competition_name=name.strip(),
                competition_country=_optional_text(country.get("name")),
                season=str(year),
                competition_type=competition_type,
                data_tier=tier,
                coverage=coverage,
                raw_payload=dict(payload),
            )
        )
    return normalized


def _data_tier(coverage: dict[str, bool]) -> str:
    """Classify only the provider-declared coverage; never infer missing metrics."""
    if (
        coverage["events"]
        and coverage["lineups"]
        and coverage["statistics_fixtures"]
    ):
        return "rich_match_data"
    if (
        coverage["events"]
        or coverage["lineups"]
        or coverage["statistics_fixtures"]
    ):
        return "standard_match_data"
    return "results_only"


def _mapping(value: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    result = value.get(key)
    if not isinstance(result, Mapping):
        raise ValueError(f"{key} must be an object")
    return result


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None
