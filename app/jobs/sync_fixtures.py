"""Scheduled API-Football and ESPN fixture synchronization for Render Cron."""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime, timedelta, timezone

from app.core.config import Settings, get_settings
from app.data.ingestion.fixtures import FixtureIngestionService
from app.data.normalization.fixtures import normalize_espn_event
from app.data.providers.api_football import ApiFootballClient, ApiFootballError
from app.data.providers.espn import ESPNClient, ESPNError
from app.data.supabase_client import create_supabase_client

logger = logging.getLogger("dfis.sync")
API_FOOTBALL_COMPETITIONS = {
    39: "Premier League",
    140: "La Liga",
    135: "Serie A",
    78: "Bundesliga",
    61: "Ligue 1",
    2: "UEFA Champions League",
}


def _api_league_ids(settings: Settings) -> tuple[int, ...]:
    result: list[int] = []
    for raw in settings.api_football_leagues.split(","):
        value = raw.strip()
        if value:
            league_id = int(value)
            if league_id <= 0:
                raise ValueError("API-Football league IDs must be positive integers")
            result.append(league_id)
    return tuple(dict.fromkeys(result))


def _espn_leagues(settings: Settings) -> tuple[tuple[str, str], ...]:
    result: list[tuple[str, str]] = []
    for raw in settings.espn_soccer_leagues.split(","):
        entry = raw.strip()
        if not entry:
            continue
        slug, separator, name = entry.partition("=")
        if not separator or not slug.strip() or not name.strip():
            raise ValueError("DFIS_ESPN_SOCCER_LEAGUES must use slug=Canonical name pairs")
        result.append((slug.strip(), name.strip()))
    return tuple(result)


def _months(start: datetime, end: datetime) -> tuple[str, ...]:
    month = start.year * 12 + start.month - 1
    last = end.year * 12 + end.month - 1
    values = []
    while month <= last:
        year, month_zero = divmod(month, 12)
        values.append(f"{year:04d}{month_zero + 1:02d}")
        month += 1
    return tuple(values)


async def _sync_api_football_schedule(
    settings: Settings, ingestion: FixtureIngestionService, now: datetime
) -> int:
    secret = settings.api_football_key
    if secret is None or not secret.get_secret_value().strip():
        logger.warning("API_FOOTBALL_KEY is not configured; skipping API-Football schedule sync")
        return 0
    season = now.year if now.month >= 7 else now.year - 1
    start = (now - timedelta(days=14)).date().isoformat()
    end = (now + timedelta(days=settings.sync_lookahead_days)).date().isoformat()
    imported = 0
    async with ApiFootballClient(settings) as api:
        for league_id in _api_league_ids(settings):
            result = await api.fixtures(
                league=league_id,
                season=season,
                **{"from": start, "to": end},
                timezone="UTC",
            )
            summary = ingestion.ingest_records(result.response)
            imported += summary.imported
            logger.info(
                "API-Football schedule league=%s received=%s imported=%s skipped=%s",
                league_id,
                summary.received,
                summary.imported,
                summary.skipped,
            )
    return imported


async def _sync_api_football_live(
    settings: Settings, ingestion: FixtureIngestionService
) -> int:
    secret = settings.api_football_key
    if secret is None or not secret.get_secret_value().strip():
        logger.warning("API_FOOTBALL_KEY is not configured; skipping API-Football live sync")
        return 0
    selected = set(_api_league_ids(settings))
    async with ApiFootballClient(settings) as api:
        result = await api.live_fixtures()
    records = [
        item for item in result.response
        if isinstance(item.get("league"), dict) and item["league"].get("id") in selected
    ]
    summary = ingestion.ingest_records(records)
    logger.info(
        "API-Football live received=%s imported=%s skipped=%s",
        summary.received,
        summary.imported,
        summary.skipped,
    )
    return summary.imported


def _competitions_with_matches_near_kickoff(db: object, now: datetime) -> set[str]:
    """Return competitions with a scheduled/live fixture in the recent/near window."""
    try:
        fixtures = (
            db.table("matches")
            .select("competition_id,kickoff_at,status")
            .gte("kickoff_at", (now - timedelta(hours=3)).isoformat())
            .lte("kickoff_at", (now + timedelta(hours=2)).isoformat())
            .limit(200)
            .execute()
            .data
            or []
        )
        competition_ids = list({row["competition_id"] for row in fixtures if row.get("competition_id")})
        if not competition_ids:
            return set()
        competitions = (
            db.table("competitions")
            .select("competition_id,canonical_name")
            .in_("competition_id", competition_ids)
            .execute()
            .data
            or []
        )
    except Exception:
        logger.exception("Could not check the fixture window; skipping provider live calls")
        return set()
    return {str(row.get("canonical_name")) for row in competitions if row.get("canonical_name")}


async def _sync_espn(
    settings: Settings,
    ingestion: FixtureIngestionService,
    now: datetime,
    *,
    live_only: bool,
) -> int:
    imported = 0
    leagues = _espn_leagues(settings)
    if live_only:
        dates = (now.strftime("%Y%m%d"),)
    else:
        dates = _months(now - timedelta(days=14), now + timedelta(days=settings.sync_lookahead_days))

    async with ESPNClient(timeout_seconds=settings.espn_timeout_seconds) as api:
        for league_slug, competition_name in leagues:
            for date_filter in dates:
                try:
                    events = await api.scoreboard(league_slug, dates=date_filter)
                except ESPNError:
                    logger.exception(
                        "ESPN sync failed league=%s dates=%s", league_slug, date_filter
                    )
                    continue
                normalized = []
                for event in events:
                    try:
                        fixture = normalize_espn_event(
                            event,
                            league_slug=league_slug,
                            competition_name=competition_name,
                        )
                    except (KeyError, TypeError, ValueError):
                        continue
                    if live_only and fixture.status.value not in {"live", "finished"}:
                        continue
                    normalized.append(fixture)
                summary = ingestion.ingest_normalized_records(normalized)
                imported += summary.imported
                logger.info(
                    "ESPN league=%s dates=%s received=%s imported=%s skipped=%s",
                    league_slug,
                    date_filter,
                    summary.received,
                    summary.imported,
                    summary.skipped,
                )
    return imported


async def run_sync(mode: str = "schedule", settings: Settings | None = None) -> None:
    """Run one bounded synchronization batch."""
    configured = settings or get_settings()
    db = create_supabase_client(configured)
    ingestion_by_provider = {
        "api_football": FixtureIngestionService(db, provider_name="api_football"),
        "espn": FixtureIngestionService(db, provider_name="espn"),
    }
    now = datetime.now(timezone.utc)
    imported = 0

    if mode in {"schedule", "all"}:
        if configured.api_football_sync_enabled:
            try:
                imported += await _sync_api_football_schedule(
                    configured, ingestion_by_provider["api_football"], now
                )
            except ApiFootballError:
                logger.exception("API-Football schedule sync failed")
        imported += await _sync_espn(
            configured, ingestion_by_provider["espn"], now, live_only=False
        )
    if mode in {"live", "all"}:
        current_competitions = _competitions_with_matches_near_kickoff(db, now)
        api_competition_names = ({
            API_FOOTBALL_COMPETITIONS[league_id]
            for league_id in _api_league_ids(configured)
            if league_id in API_FOOTBALL_COMPETITIONS
        } if configured.api_football_sync_enabled else set())
        poll_period = configured.api_football_live_poll_minutes
        should_poll_api = now.minute % poll_period < 15
        if should_poll_api and current_competitions & api_competition_names:
            try:
                imported += await _sync_api_football_live(
                    configured, ingestion_by_provider["api_football"]
                )
            except ApiFootballError:
                logger.exception("API-Football live sync failed")
        elif not (current_competitions & api_competition_names):
            logger.info("No API-Football match in the live window; skipping provider request")
        else:
            logger.info("API-Football live poll interval not due; skipping provider request")
        # ESPN uses an undocumented public endpoint; poll it hourly, at minute 0,
        # to limit load while keeping ESPN-only competitions reasonably fresh.
        espn_competition_names = {name for _, name in _espn_leagues(configured)}
        if now.minute < 15 and current_competitions & espn_competition_names:
            imported += await _sync_espn(
                configured, ingestion_by_provider["espn"], now, live_only=True
            )

    logger.info("DFIS fixture sync finished mode=%s imported=%s", mode, imported)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("schedule", "live", "all"), nargs="?", default="schedule")
    args = parser.parse_args()
    logging.basicConfig(level=get_settings().log_level.upper(), format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(run_sync(args.mode))


if __name__ == "__main__":
    main()
