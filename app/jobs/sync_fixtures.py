"""Scheduled API-Football and ESPN fixture synchronization for Render Cron."""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime, timedelta, timezone

from app.core.config import Settings, get_settings
from app.data.ingestion.fixtures import FixtureIngestionService
from app.jobs.collect_match_history import run_history_collection
from app.jobs.football_data_fallback import sync_football_data_competition
from app.jobs.import_football_charts_history import run_historical_seed
from app.jobs.learn_team_strength import learn_completed_matches
from app.data.ingestion.enrichment import (
    find_espn_match,
    get_espn_provider_match_id,
    persist_espn_match_data,
    persist_supplemental_data,
)
from app.data.ingestion.team_match_facts import mark_match_collection, persist_espn_team_facts
from app.data.ingestion.team_match_facts import get_collected_match_ids
from app.data.normalization.fixtures import normalize_api_football_fixture, normalize_espn_event
from app.data.providers.api_football import ApiFootballClient, ApiFootballError
from app.data.providers.espn import ESPNClient, ESPNError
from app.data.supabase_client import create_supabase_client
from app.jobs.api_fallback import sync_api_fallback_competition

logger = logging.getLogger("dfis.sync")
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


def _same_name(left: str, right: str) -> bool:
    def normalize(value: str) -> str:
        return "".join(character.casefold() for character in value if character.isalnum())

    return normalize(left) == normalize(right)


async def _enrich_espn_fixtures(settings: Settings, db: object, now: datetime) -> int:
    """Use API-Football only to enrich a match already present in ESPN."""
    secret = settings.api_football_key
    if secret is None or not secret.get_secret_value().strip():
        logger.warning("API_FOOTBALL_KEY is not configured; skipping ESPN match enrichment")
        return 0
    if settings.api_football_enrichment_fixture_limit == 0:
        logger.info("API-Football match enrichment disabled by fixture limit")
        return 0
    season = now.year if now.month >= 7 else now.year - 1
    start = (now - timedelta(days=14)).date().isoformat()
    end = (now + timedelta(days=settings.sync_lookahead_days)).date().isoformat()
    enriched = 0
    examined: set[str] = set()
    already_checked = get_collected_match_ids(db, provider="api_football", task="field_enrichment")
    async with ApiFootballClient(settings) as api, ESPNClient(timeout_seconds=settings.espn_timeout_seconds) as espn:
        for league_id in _api_league_ids(settings):
            result = await api.fixtures(
                league=league_id,
                season=season,
                **{"from": start, "to": end},
                timezone="UTC",
            )
            for record in result.response:
                try:
                    fixture = normalize_api_football_fixture(record)
                except (KeyError, TypeError, ValueError):
                    continue
                match_id = find_espn_match(db, fixture)
                if (
                    match_id is None
                    or match_id in examined
                    or match_id in already_checked
                    or fixture.status.value != "finished"
                ):
                    continue
                examined.add(match_id)
                espn_event_id = get_espn_provider_match_id(db, match_id)
                espn_slug = next(
                    (slug for slug, name in _espn_leagues(settings)
                     if _same_name(name, fixture.competition_name)),
                    None,
                )
                if espn_event_id is None or espn_slug is None:
                    logger.info("Cannot resolve ESPN source for matched fixture=%s; skip enrichment", fixture.provider_match_id)
                    continue
                try:
                    espn_summary = await espn.summary(espn_slug, espn_event_id)
                except ESPNError:
                    logger.exception("Cannot verify ESPN fields for matched fixture=%s; skip API detail calls", fixture.provider_match_id)
                    continue
                espn_data = persist_espn_match_data(
                    db, match_id=match_id, event_id=espn_event_id, summary=espn_summary
                )
                persist_espn_team_facts(
                    db, match_id=match_id, event_id=espn_event_id, summary=espn_summary
                )
                mark_match_collection(
                    db, match_id=match_id, provider="espn", task="match_summary",
                    fields=sorted(espn_data),
                )
                missing = {"xg_home", "xg_away", "player_ratings"} - set(espn_data)
                if not missing:
                    logger.info("ESPN already supplies target fields for fixture=%s; API detail calls skipped", espn_event_id)
                    if len(examined) >= settings.api_football_enrichment_fixture_limit:
                        return enriched
                    continue
                try:
                    stats_response = (
                        await api.fixture_statistics(fixture.provider_match_id)
                        if {"xg_home", "xg_away"} & missing else None
                    )
                    players_response = (
                        await api.fixture_players(fixture.provider_match_id)
                        if "player_ratings" in missing else None
                    )
                except ApiFootballError:
                    logger.exception("API-Football detail unavailable for matched ESPN fixture=%s", fixture.provider_match_id)
                    continue
                saved = persist_supplemental_data(
                    db,
                    match_id=match_id,
                    api_fixture_id=fixture.provider_match_id,
                    stats=stats_response.response if stats_response else [],
                    players=players_response.response if players_response else [],
                    raw_home_team=fixture.home_team_name,
                    raw_away_team=fixture.away_team_name,
                    raw_competition_name=fixture.competition_name,
                    missing_fields=missing,
                )
                if saved:
                    enriched += 1
                mark_match_collection(
                    db, match_id=match_id, provider="api_football", task="field_enrichment",
                    fields=sorted(missing),
                )
                if len(examined) >= settings.api_football_enrichment_fixture_limit:
                    logger.info("Reached API-Football enrichment fixture limit=%s", settings.api_football_enrichment_fixture_limit)
                    return enriched
    logger.info("ESPN-only fixture set matched API-Football=%s enriched=%s", len(examined), enriched)
    return enriched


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
    db: object | None = None,
    fallback_ingestion: FixtureIngestionService | None = None,
    football_data_ingestion: FixtureIngestionService | None = None,
) -> int:
    imported = 0
    leagues = _espn_leagues(settings)
    if live_only:
        dates = (now.strftime("%Y%m%d"),)
    else:
        dates = _months(now - timedelta(days=14), now + timedelta(days=settings.sync_lookahead_days))

    async with ESPNClient(timeout_seconds=settings.espn_timeout_seconds) as api:
        for league_slug, competition_name in leagues:
            failed_dates: list[str] = []
            for date_filter in dates:
                try:
                    events = await api.scoreboard(league_slug, dates=date_filter)
                except ESPNError:
                    logger.exception(
                        "ESPN sync failed league=%s dates=%s", league_slug, date_filter
                    )
                    failed_dates.append(date_filter)
                    if not live_only:
                        break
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
            if (
                not live_only
                and failed_dates
                and db is not None
                and football_data_ingestion is not None
            ):
                start = (now - timedelta(days=14)).date()
                end = (now + timedelta(days=settings.sync_lookahead_days)).date()
                fallback_imported = await sync_football_data_competition(
                    settings,
                    espn_slug=league_slug,
                    competition_name=competition_name,
                    start=start,
                    end=end,
                    ingestion=football_data_ingestion,
                )
                if fallback_imported is not None:
                    imported += fallback_imported
                elif fallback_ingestion is not None:
                    api_fallback_imported = await sync_api_fallback_competition(
                        settings,
                        espn_slug=league_slug,
                        competition_name=competition_name,
                        start=start,
                        end=end,
                        ingestion=fallback_ingestion,
                        db=db,
                    )
                    if api_fallback_imported is not None:
                        imported += api_fallback_imported
    return imported


async def run_sync(mode: str = "schedule", settings: Settings | None = None) -> None:
    """Run one bounded synchronization batch."""
    configured = settings or get_settings()
    db = create_supabase_client(configured)
    espn_ingestion = FixtureIngestionService(db, provider_name="espn")
    api_ingestion = FixtureIngestionService(db, provider_name="api_football")
    football_data_ingestion = FixtureIngestionService(db, provider_name="football_data")
    now = datetime.now(timezone.utc)
    imported = 0

    if mode in {"schedule", "all"}:
        # This one-time seed is independent of live schedule providers; run it
        # first so an ESPN outage cannot prevent initial historical training data.
        try:
            await run_historical_seed(configured, db=db)
        except Exception:
            logger.exception("Football Charts historical seed failed")
        imported += await _sync_espn(
            configured, espn_ingestion, now, live_only=False,
            db=db, fallback_ingestion=api_ingestion,
            football_data_ingestion=football_data_ingestion,
        )
        if configured.api_football_sync_enabled:
            try:
                espn_sources = (
                    db.table("match_sources")
                    .select("match_id")
                    .eq("provider", "espn")
                    .limit(1)
                    .execute()
                    .data
                    or []
                )
                if espn_sources:
                    imported += await _enrich_espn_fixtures(configured, db, now)
                else:
                    logger.info("Skipping API-Football field enrichment: no ESPN-backed matches exist yet")
            except ApiFootballError:
                logger.exception("API-Football ESPN-match enrichment failed")
        try:
            imported, details = await run_history_collection(configured, db=db)
            logger.info("Historical backfill added fixtures=%s detail_rows=%s", imported, details)
        except Exception:
            logger.exception("ESPN historical backfill failed")
        try:
            learn_completed_matches(configured, db=db)
        except Exception:
            logger.exception("Completed-match team learning failed")
    if mode in {"live", "all"}:
        current_competitions = _competitions_with_matches_near_kickoff(db, now)
        # ESPN uses an undocumented public endpoint; poll it hourly, at minute 0,
        # to limit load while keeping ESPN-only competitions reasonably fresh.
        espn_competition_names = {name for _, name in _espn_leagues(configured)}
        if now.minute < 15 and current_competitions & espn_competition_names:
            imported += await _sync_espn(
                configured, espn_ingestion, now, live_only=True,
                db=db, fallback_ingestion=api_ingestion,
                football_data_ingestion=football_data_ingestion,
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
