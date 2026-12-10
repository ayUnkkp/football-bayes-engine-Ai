"""Curated priority competitions for DFIS.

This catalog marks competitions that receive priority treatment. It is NOT an
ingestion allowlist: valid competitions from configured providers may also be
ingested and classified as extended coverage.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CompetitionPriority:
    provider: str
    league_id: int
    canonical_name: str
    country: str
    competition_kind: str


CORE_API_FOOTBALL_COMPETITIONS: tuple[CompetitionPriority, ...] = (
    CompetitionPriority("api_football", 39, "Premier League", "England", "league"),
    CompetitionPriority("api_football", 140, "La Liga", "Spain", "league"),
    CompetitionPriority("api_football", 135, "Serie A", "Italy", "league"),
    CompetitionPriority("api_football", 78, "Bundesliga", "Germany", "league"),
    CompetitionPriority("api_football", 61, "Ligue 1", "France", "league"),
    CompetitionPriority("api_football", 2, "UEFA Champions League", "World", "cup"),
)


def is_core_competition(provider: str, league_id: int) -> bool:
    """Return whether a provider competition is in DFIS's priority group."""
    return any(
        item.provider == provider and item.league_id == league_id
        for item in CORE_API_FOOTBALL_COMPETITIONS
    )
