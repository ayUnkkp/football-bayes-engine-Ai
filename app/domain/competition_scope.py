"""DFIS initial competition scope.

Only the five major European domestic leagues and UEFA Champions League are
in scope for the initial release. Season values are resolved dynamically by
the ingestion scheduler; provider league IDs are stable across seasons.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CompetitionScope:
    provider: str
    league_id: int
    canonical_name: str
    country: str
    competition_kind: str


API_FOOTBALL_COMPETITIONS: tuple[CompetitionScope, ...] = (
    CompetitionScope("api_football", 39, "Premier League", "England", "league"),
    CompetitionScope("api_football", 140, "La Liga", "Spain", "league"),
    CompetitionScope("api_football", 135, "Serie A", "Italy", "league"),
    CompetitionScope("api_football", 78, "Bundesliga", "Germany", "league"),
    CompetitionScope("api_football", 61, "Ligue 1", "France", "league"),
    CompetitionScope("api_football", 2, "UEFA Champions League", "World", "cup"),
)

SUPPORTED_LEAGUE_IDS: frozenset[int] = frozenset(
    competition.league_id for competition in API_FOOTBALL_COMPETITIONS
)

SUPPORTED_COMPETITION_NAMES: frozenset[str] = frozenset(
    competition.canonical_name for competition in API_FOOTBALL_COMPETITIONS
)


def is_supported_competition(league_id: int) -> bool:
    """Return whether an API-Football competition belongs to the initial scope."""
    return league_id in SUPPORTED_LEAGUE_IDS
