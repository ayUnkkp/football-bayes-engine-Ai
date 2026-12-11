"""Bounded football-data.org fallback for ESPN schedule transport failures."""

from __future__ import annotations

import logging
from datetime import date

from app.core.config import Settings
from app.data.ingestion.fixtures import FixtureIngestionService
from app.data.normalization.fixtures import normalize_football_data_match
from app.data.providers.football_data import FootballDataClient, FootballDataError

logger = logging.getLogger("dfis.sync")

ESPN_TO_FOOTBALL_DATA = {
    "eng.1": "PL",
    "esp.1": "PD",
    "ita.1": "SA",
    "ger.1": "BL1",
    "fra.1": "FL1",
    "uefa.champions": "CL",
}


async def sync_football_data_competition(
    settings: Settings,
    *,
    espn_slug: str,
    competition_name: str,
    start: date,
    end: date,
    ingestion: FixtureIngestionService,
) -> int | None:
    """Fetch one configured competition; return None when unavailable or unsupported."""
    secret = settings.football_data_key
    if secret is None or not secret.get_secret_value().strip():
        logger.warning(
            "FOOTBALL_DATA_KEY missing; ESPN league=%s remains unsynced", espn_slug
        )
        return None
    competition_code = ESPN_TO_FOOTBALL_DATA.get(espn_slug)
    if competition_code is None:
        logger.warning(
            "football-data.org has no configured mapping for ESPN league=%s", espn_slug
        )
        return None

    try:
        async with FootballDataClient(settings) as api:
            matches = await api.matches(competition_code, start=start, end=end)
        normalized = []
        for match in matches:
            try:
                normalized.append(
                    normalize_football_data_match(
                        match,
                        competition_code=competition_code,
                        competition_name=competition_name,
                    )
                )
            except (KeyError, TypeError, ValueError):
                logger.warning(
                    "Skipping invalid football-data.org match competition=%s match_id=%s",
                    competition_code,
                    match.get("id"),
                )
        summary = ingestion.ingest_normalized_records(normalized)
        logger.info(
            "football-data.org fallback league=%s code=%s received=%s imported=%s skipped=%s",
            espn_slug,
            competition_code,
            summary.received,
            summary.imported,
            summary.skipped,
        )
        return summary.imported
    except FootballDataError:
        logger.exception("football-data.org fallback failed league=%s", espn_slug)
        return None
