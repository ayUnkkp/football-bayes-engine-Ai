"""Incrementally backfill ESPN match results and model-ready team facts."""

from __future__ import annotations

import argparse
import asyncio
import calendar
import logging
from datetime import date, datetime, timezone
from typing import Any

from app.core.config import Settings, get_settings
from app.data.ingestion.enrichment import persist_espn_match_data
from app.data.ingestion.fixtures import FixtureIngestionService
from app.data.ingestion.team_match_facts import (
    get_collected_match_ids,
    mark_match_collection,
    persist_espn_team_facts,
    read_history_cursor,
    write_history_cursor,
)
from app.data.normalization.fixtures import normalize_espn_event
from app.data.providers.espn import ESPNClient, ESPNError
from app.data.supabase_client import create_supabase_client
from app.jobs.api_fallback import sync_api_fallback_competition
from app.jobs.football_data_fallback import sync_football_data_competition

logger = logging.getLogger("dfis.history")
DETAIL_TASK = "match_summary"


def _next_month(month: str) -> str:
    year, number = (int(part) for part in month.split("-"))
    return f"{year + (number == 12):04d}-{1 if number == 12 else number + 1:02d}"


def _month_end_exclusive(month: str) -> str:
    return f"{_next_month(month)}-01T00:00:00+00:00"


def _all_rows(db: Any, table: str, columns: str, *, filters: list[tuple[str, str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    offset = 0
    page_size = 1000
    while True:
        query = db.table(table).select(columns)
        for operation, field, value in filters:
            query = getattr(query, operation)(field, value)
        page = query.range(offset, offset + page_size - 1).execute().data or []
        result.extend(page)
        if len(page) < page_size:
            return result
        offset += page_size


async def run_history_collection(
    settings: Settings | None = None, *, db: Any | None = None
) -> tuple[int, int]:
    configured = settings or get_settings()
    db = db or create_supabase_client(configured)
    ingestion = FixtureIngestionService(db, provider_name="espn")
    api_ingestion = FixtureIngestionService(db, provider_name="api_football")
    football_data_ingestion = FixtureIngestionService(db, provider_name="football_data")
    start = date.fromisoformat(configured.history_start_date)
    start_month = start.strftime("%Y-%m")
    current_month = datetime.now(timezone.utc).strftime("%Y-%m")
    scoreboard_count = 0

    async with ESPNClient(timeout_seconds=configured.espn_timeout_seconds) as espn:
        for league_slug, competition_name in _espn_leagues(configured):
            month = read_history_cursor(db, league_slug, start_month)
            for _ in range(configured.history_months_per_run):
                if month > current_month:
                    break
                try:
                    events = await espn.scoreboard(league_slug, dates=month.replace("-", ""))
                except ESPNError:
                    logger.exception("History scoreboard failed league=%s month=%s", league_slug, month)
                    year, month_number = (int(value) for value in month.split("-"))
                    last_day = calendar.monthrange(year, month_number)[1]
                    month_start = date(year, month_number, 1)
                    month_end = date(year, month_number, last_day)
                    fallback_imported = await sync_football_data_competition(
                        configured,
                        espn_slug=league_slug,
                        competition_name=competition_name,
                        start=month_start,
                        end=month_end,
                        ingestion=football_data_ingestion,
                    )
                    fallback_name = "football-data.org"
                    if fallback_imported is None:
                        fallback_imported = await sync_api_fallback_competition(
                            configured,
                            espn_slug=league_slug,
                            competition_name=competition_name,
                            start=month_start,
                            end=month_end,
                            ingestion=api_ingestion,
                            db=db,
                        )
                        fallback_name = "API-Football"
                    if fallback_imported is None:
                        break
                    scoreboard_count += fallback_imported
                    month = _next_month(month)
                    write_history_cursor(db, league_slug, month)
                    logger.info(
                        "History %s fallback league=%s imported=%s next_month=%s",
                        fallback_name, league_slug, fallback_imported, month,
                    )
                    continue
                normalized = []
                for event in events:
                    try:
                        normalized.append(normalize_espn_event(
                            event,
                            league_slug=league_slug,
                            competition_name=competition_name,
                        ))
                    except (KeyError, TypeError, ValueError):
                        continue
                summary = ingestion.ingest_normalized_records(normalized)
                scoreboard_count += summary.imported
                month = _next_month(month)
                write_history_cursor(db, league_slug, month)
                logger.info(
                    "History calendar league=%s imported=%s skipped=%s next_month=%s",
                    league_slug, summary.imported, summary.skipped, month,
                )

        start_at = f"{start.isoformat()}T00:00:00+00:00"
        end_at = datetime.now(timezone.utc).isoformat()
        matches = _all_rows(db, "matches", "match_id,kickoff_at,status", filters=[
            ("gte", "kickoff_at", start_at), ("lt", "kickoff_at", end_at), ("eq", "status", "finished"),
        ])
        match_by_id = {str(row["match_id"]): row for row in matches if row.get("match_id")}
        sources = _all_rows(db, "match_sources", "match_id,provider_match_id,raw_competition_name", filters=[
            ("eq", "provider", "espn"),
        ])
        source_by_match = {
            str(row["match_id"]): row for row in sources
            if str(row.get("match_id")) in match_by_id
        }
        collected = get_collected_match_ids(db, provider="espn", task=DETAIL_TASK)
        candidates = [
            (match_by_id[match_id], source)
            for match_id, source in source_by_match.items()
            if match_id not in collected
        ]
        candidates.sort(key=lambda pair: str(pair[0].get("kickoff_at") or ""))
        slug_by_name = {_normalize(name): slug for slug, name in _espn_leagues(configured)}
        details_count = 0
        for match, source in candidates[: configured.history_details_per_run]:
            match_id = str(match["match_id"])
            event_id = str(source["provider_match_id"])
            slug = slug_by_name.get(_normalize(str(source.get("raw_competition_name") or "")))
            if not slug:
                continue
            try:
                payload = await espn.summary(slug, event_id)
                data = persist_espn_match_data(
                    db, match_id=match_id, event_id=event_id, summary=payload
                )
                persist_espn_team_facts(
                    db, match_id=match_id, event_id=event_id, summary=payload
                )
                fields = sorted(data)
                mark_match_collection(
                    db, match_id=match_id, provider="espn", task=DETAIL_TASK,
                    fields=fields, status="collected",
                )
                details_count += 1
            except Exception as exc:
                logger.exception("ESPN detail collection failed event=%s", event_id)
                mark_match_collection(
                    db, match_id=match_id, provider="espn", task=DETAIL_TASK,
                    fields=[], status="retry", error=str(exc)[:500],
                )
        logger.info(
            "History batch complete calendar_fixtures=%s match_details=%s pending_details=%s",
            scoreboard_count, details_count, max(0, len(candidates) - details_count),
        )
        return scoreboard_count, details_count


def _espn_leagues(settings: Settings) -> tuple[tuple[str, str], ...]:
    pairs = []
    for raw in settings.espn_soccer_leagues.split(","):
        slug, separator, name = raw.strip().partition("=")
        if separator and slug.strip() and name.strip():
            pairs.append((slug.strip(), name.strip()))
    return tuple(pairs)


def _normalize(value: str) -> str:
    return "".join(character.casefold() for character in value if character.isalnum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    logging.basicConfig(
        level=get_settings().log_level.upper(),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    asyncio.run(run_history_collection())


if __name__ == "__main__":
    main()
