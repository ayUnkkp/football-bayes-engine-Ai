"""Bounded API-Football fallback for competitions configured in the ESPN feed."""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import date

from app.core.config import Settings
from app.data.budget import RequestBudgetError
from app.data.ingestion.fixtures import FixtureIngestionService
from app.data.ingestion.team_match_facts import persist_provider_result_facts
from app.data.normalization.fixtures import normalize_api_football_fixture
from app.data.providers.api_football import ApiFootballClient, ApiFootballError

logger = logging.getLogger("dfis.sync")

# Only allow API-Football to fill transport gaps for the six configured ESPN feeds.
ESPN_TO_API_FOOTBALL_LEAGUE = {
    "eng.1": 39,
    "esp.1": 140,
    "ita.1": 135,
    "ger.1": 78,
    "fra.1": 61,
    "uefa.champions": 2,
}


def api_fallback_league_id(settings: Settings, espn_slug: str) -> int | None:
    league_id = ESPN_TO_API_FOOTBALL_LEAGUE.get(espn_slug)
    configured_ids = {
        int(value.strip())
        for value in settings.api_football_leagues.split(",")
        if value.strip()
    }
    return league_id if league_id in configured_ids else None


def _season_ranges(start: date, end: date) -> list[tuple[int, date, date]]:
    """Split inclusive date range at the July season boundary used by API-Football."""
    ranges: list[tuple[int, date, date]] = []
    cursor = start
    while cursor <= end:
        season = cursor.year if cursor.month >= 7 else cursor.year - 1
        boundary = date(season + 1, 7, 1)
        segment_end = min(end, date.fromordinal(boundary.toordinal() - 1))
        ranges.append((season, cursor, segment_end))
        cursor = date.fromordinal(segment_end.toordinal() + 1)
    return ranges


async def sync_api_fallback_competition(
    settings: Settings,
    *,
    espn_slug: str,
    competition_name: str,
    start: date,
    end: date,
    ingestion: FixtureIngestionService,
    db: object,
) -> int | None:
    """Fetch only the matching configured league when ESPN is unavailable."""
    if not settings.api_football_sync_enabled:
        logger.warning("API-Football fallback disabled; ESPN league=%s remains unsynced", espn_slug)
        return None
    secret = settings.api_football_key
    if secret is None or not secret.get_secret_value().strip():
        logger.warning("API_FOOTBALL_KEY missing; ESPN league=%s remains unsynced", espn_slug)
        return None
    league_id = api_fallback_league_id(settings, espn_slug)
    if league_id is None:
        logger.warning("No configured API-Football league mapping for ESPN league=%s", espn_slug)
        return None

    imported = 0
    try:
        async with ApiFootballClient(settings) as api:
            for season, range_start, range_end in _season_ranges(start, end):
                response = await api.fixtures(
                    league=league_id,
                    season=season,
                    **{"from": range_start.isoformat(), "to": range_end.isoformat()},
                    timezone="UTC",
                )
                normalized = []
                for record in response.response:
                    try:
                        fixture = normalize_api_football_fixture(record)
                    except (KeyError, TypeError, ValueError):
                        continue
                    # Preserve the ESPN-configured canonical competition identity while
                    # keeping API-Football as the explicit source in match_sources.
                    normalized.append(replace(fixture, competition_name=competition_name))
                summary = ingestion.ingest_normalized_records(normalized)
                imported += summary.imported
                persist_provider_result_facts(
                    db,
                    provider="api_football",
                    provider_match_ids=[fixture.provider_match_id for fixture in normalized],
                )
                logger.info(
                    "API-Football fallback league=%s season=%s received=%s imported=%s",
                    espn_slug, season, summary.received, summary.imported,
                )
    except (ApiFootballError, RequestBudgetError):
        logger.exception("API-Football fallback failed league=%s", espn_slug)
        return None
    return imported
