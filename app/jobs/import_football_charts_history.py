"""One-time, idempotent import of openly licensed recent match results."""

from __future__ import annotations

import asyncio
import csv
from dataclasses import replace
import hashlib
import io
import logging
from datetime import date, datetime, timezone
from typing import Any
from uuid import uuid4

import httpx

from app.core.config import Settings, get_settings
from app.data.ingestion.fixtures import FixtureIngestionService
from app.data.ingestion.team_match_facts import read_history_cursor, write_history_cursor
from app.data.normalization.fixtures import NormalizedFixture
from app.data.normalization.teams import normalize_team_name
from app.domain.enums import CompetitionType, MatchStatus
from app.data.supabase_client import create_supabase_client

logger = logging.getLogger("dfis.history")

DATASET_VERSION = "2026.10"
DATASET_URL = (
    "https://zenodo.org/records/23348754/files/football_charts_matches.csv?download=1"
)
DATASET_ATTRIBUTION = "Data: Football Charts (football-charts.com), CC BY 4.0"
DATASET_LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
COMPLETION_MONTH = "2026-07"
CURSOR_KEY = f"football_charts:{DATASET_VERSION}"

COMPETITIONS = {
    ("England", "Premier League"): ("eng.1", "Premier League", 380),
    ("Spain", "La Liga"): ("esp.1", "La Liga", 380),
    ("Italy", "Serie A"): ("ita.1", "Serie A", 380),
    ("Germany", "Bundesliga"): ("ger.1", "Bundesliga", 306),
    ("France", "Ligue 1"): ("fra.1", "Ligue 1", 306),
}
SEASONS = {"2023-2024", "2024-2025", "2025-2026"}
BATCH_SIZE = 250


async def _fetch_dataset_csv() -> str:
    async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
        response = await client.get(DATASET_URL)
        response.raise_for_status()
    return response.text


def _stable_provider_id(fixture: NormalizedFixture) -> str:
    identity = "|".join(
        (
            str(fixture.league_id),
            fixture.season,
            fixture.kickoff_at.date().isoformat(),
            normalize_team_name(fixture.home_team_name),
            normalize_team_name(fixture.away_team_name),
        )
    )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]
    return f"fc-{digest}"


def parse_dataset(csv_text: str) -> dict[tuple[str, str], list[NormalizedFixture]]:
    """Select the five top leagues and validate finished results before writes."""
    grouped: dict[tuple[str, str], list[NormalizedFixture]] = {}
    seen: set[str] = set()
    for row in csv.DictReader(io.StringIO(csv_text)):
        descriptor = COMPETITIONS.get((row.get("country", ""), row.get("league_name", "")))
        season_text = row.get("season", "")
        if descriptor is None or season_text not in SEASONS:
            continue
        slug, competition_name, _ = descriptor
        try:
            match_date = date.fromisoformat(row["match_date"])
            kickoff_raw = row.get("kickoff_utc") or f"{match_date.isoformat()}T12:00:00Z"
            kickoff = datetime.fromisoformat(kickoff_raw.replace("Z", "+00:00"))
            if kickoff.tzinfo is None or kickoff.utcoffset() is None:
                raise ValueError("kickoff_utc must include a timezone")
            home_score = int(row["home_goals"])
            away_score = int(row["away_goals"])
            home_name = row["home_team"].strip()
            away_name = row["away_team"].strip()
            season = str(int(season_text[:4]))
            if min(home_score, away_score) < 0 or not home_name or not away_name:
                raise ValueError("match names and non-negative full-time scores are required")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid Football Charts result row league={competition_name} season={season_text}"
            ) from exc

        fixture = NormalizedFixture(
            provider_match_id="pending",
            league_id=slug,
            competition_name=competition_name,
            competition_country=row.get("country") or None,
            season=season,
            competition_type=CompetitionType.LEAGUE,
            kickoff_at=kickoff.astimezone(timezone.utc),
            status=MatchStatus.FINISHED,
            home_team_name=home_name,
            away_team_name=away_name,
            home_team_country=row.get("country") or None,
            away_team_country=row.get("country") or None,
            home_score=home_score,
            away_score=away_score,
        )
        provider_id = _stable_provider_id(fixture)
        if provider_id in seen:
            raise ValueError(f"Duplicate Football Charts fixture identity {provider_id}")
        seen.add(provider_id)
        fixture = replace(fixture, provider_match_id=provider_id)
        grouped.setdefault((slug, season), []).append(fixture)

    for country, league_name in COMPETITIONS:
        slug, _canonical_name, minimum_count = COMPETITIONS[(country, league_name)]
        for season_text in SEASONS:
            season = str(int(season_text[:4]))
            count = len(grouped.get((slug, season), []))
            if count < minimum_count:
                raise ValueError(
                    f"Football Charts coverage incomplete for {league_name} {season_text}: "
                    f"expected at least {minimum_count}, received {count}"
                )
    return grouped


def _all_rows(
    db: Any,
    table: str,
    columns: str,
    *,
    filters: list[tuple[str, str, Any]],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    offset = 0
    while True:
        query = db.table(table).select(columns)
        for operation, field, value in filters:
            query = getattr(query, operation)(field, value)
        rows = query.range(offset, offset + 999).execute().data or []
        result.extend(rows)
        if len(rows) < 1000:
            return result
        offset += 1000


def _chunks(rows: list[dict[str, Any]], size: int = BATCH_SIZE):
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def _match_candidate(
    candidates: list[dict[str, Any]], fixture: NormalizedFixture
) -> dict[str, Any] | None:
    ranked = []
    for row in candidates:
        try:
            kickoff = datetime.fromisoformat(
                str(row["kickoff_at"]).replace("Z", "+00:00")
            )
        except (KeyError, TypeError, ValueError):
            continue
        if kickoff.tzinfo is None or kickoff.utcoffset() is None:
            continue
        seconds = abs(
            (kickoff.astimezone(timezone.utc) - fixture.kickoff_at).total_seconds()
        )
        if seconds <= 36 * 3600:
            ranked.append((seconds, row))
    ranked.sort(key=lambda item: item[0])
    if not ranked:
        return None
    if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
        raise ValueError("Historical fixture ambiguously matches multiple canonical matches")
    return ranked[0][1]


def _upsert_batches(db: Any, table: str, rows: list[dict[str, Any]], conflict: str) -> None:
    for batch in _chunks(rows):
        db.table(table).upsert(batch, on_conflict=conflict).execute()


def _ingest_dataset(
    db: Any,
    grouped: dict[tuple[str, str], list[NormalizedFixture]],
) -> tuple[int, int]:
    resolver = FixtureIngestionService(db, provider_name="football_charts")
    team_ids: dict[str, str] = {}
    normalized_rows: list[tuple[NormalizedFixture, str, str]] = []
    competition_rows = []
    for (slug, season), fixtures in grouped.items():
        descriptor = next(value for value in COMPETITIONS.values() if value[0] == slug)
        competition_name = descriptor[1]
        competition_rows.append({
            "canonical_name": competition_name,
            "season": season,
            "competition_type": "league",
        })
        for fixture in fixtures:
            for name, country in (
                (fixture.home_team_name, fixture.home_team_country),
                (fixture.away_team_name, fixture.away_team_country),
            ):
                key = normalize_team_name(name)
                if key not in team_ids:
                    team_ids[key] = resolver._resolve_team(name, country)
            normalized_rows.append((fixture, team_ids[normalize_team_name(fixture.home_team_name)],
                                    team_ids[normalize_team_name(fixture.away_team_name)]))

    competition_data = (
        db.table("competitions")
        .upsert(competition_rows, on_conflict="canonical_name,season")
        .select("competition_id,canonical_name,season")
        .execute()
        .data
        or []
    )
    competition_ids = {
        (row["canonical_name"], str(row["season"])): str(row["competition_id"])
        for row in competition_data
    }
    competition_sources = []
    for (slug, season), _fixtures in grouped.items():
        descriptor = next(value for value in COMPETITIONS.values() if value[0] == slug)
        canonical_name = descriptor[1]
        competition_sources.append({
            "competition_id": competition_ids[(canonical_name, season)],
            "provider": "football_charts",
            "provider_competition_id": slug,
            "provider_competition_name": canonical_name,
            "provider_country": next(key[0] for key, value in COMPETITIONS.items() if value[0] == slug),
            "season": season,
            "priority_tier": "core",
            "data_tier": "standard_match_data",
            "coverage": {"fixtures": True, "events": False, "results": True},
            "raw_payload": {
                "provider": "football_charts",
                "dataset_version": DATASET_VERSION,
                "license": "CC BY 4.0",
                "attribution": DATASET_ATTRIBUTION,
                "source_url": DATASET_URL,
            },
            "last_synced_at": datetime.now(timezone.utc).isoformat(),
        })
    _upsert_batches(
        db, "competition_sources", competition_sources,
        "provider,provider_competition_id,season",
    )

    source_rows = _all_rows(
        db, "match_sources", "match_id,provider_match_id,raw_competition_name",
        filters=[("eq", "provider", "football_charts")],
    )
    source_match_ids = {str(row["provider_match_id"]): str(row["match_id"]) for row in source_rows}
    existing_matches = _all_rows(
        db, "matches",
        "match_id,competition_id,kickoff_at,home_team_id,away_team_id,home_score,away_score,status",
        filters=[("gte", "kickoff_at", "2023-01-01T00:00:00+00:00"),
                 ("lt", "kickoff_at", "2027-01-01T00:00:00+00:00")],
    )
    matches_by_teams: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in existing_matches:
        key = (str(row["competition_id"]), str(row["home_team_id"]), str(row["away_team_id"]))
        matches_by_teams.setdefault(key, []).append(row)

    match_rows: list[dict[str, Any]] = []
    source_upserts: list[dict[str, Any]] = []
    canonical_match_by_provider_id: dict[str, dict[str, Any]] = {}
    for fixture, home_team_id, away_team_id in normalized_rows:
        competition_id = competition_ids[(fixture.competition_name, fixture.season)]
        provider_id = fixture.provider_match_id
        match_id = source_match_ids.get(provider_id)
        existing = None
        if match_id:
            existing = next((row for row in existing_matches if str(row["match_id"]) == match_id), None)
        if existing is None:
            key = (competition_id, home_team_id, away_team_id)
            existing = _match_candidate(matches_by_teams.get(key, []), fixture)
            match_id = str(existing["match_id"]) if existing else str(uuid4())
        old_home_score = existing.get("home_score") if existing else None
        old_away_score = existing.get("away_score") if existing else None
        home_score = old_home_score if old_home_score is not None else fixture.home_score
        away_score = old_away_score if old_away_score is not None else fixture.away_score
        row = {
            "match_id": match_id,
            "competition_id": competition_id,
            "kickoff_at": existing.get("kickoff_at") if existing else fixture.kickoff_at.isoformat(),
            "home_team_id": home_team_id,
            "away_team_id": away_team_id,
            "home_score": home_score,
            "away_score": away_score,
            "status": existing.get("status") if existing and existing.get("status") == "finished" else "finished",
        }
        match_rows.append(row)
        canonical_match_by_provider_id[provider_id] = row
        source_upserts.append({
            "match_id": match_id,
            "provider": "football_charts",
            "provider_match_id": provider_id,
            "raw_competition_name": fixture.competition_name,
            "raw_home_team": fixture.home_team_name,
            "raw_away_team": fixture.away_team_name,
            "last_synced_at": datetime.now(timezone.utc).isoformat(),
        })

    _upsert_batches(db, "matches", match_rows, "match_id")
    _upsert_batches(db, "match_sources", source_upserts, "provider,provider_match_id")

    match_ids = [str(row["match_id"]) for row in match_rows]
    existing_facts: dict[tuple[str, str], dict[str, Any]] = {}
    for chunk_start in range(0, len(match_ids), 100):
        batch_ids = match_ids[chunk_start : chunk_start + 100]
        facts = (
            db.table("dfis_team_match_facts")
            .select("match_id,team_id,goals_for,goals_against,xg_for,xg_against,statistics,field_provenance")
            .in_("match_id", batch_ids)
            .execute()
            .data
            or []
        )
        existing_facts.update({
            (str(row["match_id"]), str(row["team_id"])): row for row in facts
        })
    fact_rows = []
    for fixture, home_team_id, away_team_id in normalized_rows:
        match = canonical_match_by_provider_id[fixture.provider_match_id]
        for side, team_id in (("home", home_team_id), ("away", away_team_id)):
            other_side = "away" if side == "home" else "home"
            prior = existing_facts.get((match["match_id"], team_id), {})
            provenance = dict(prior.get("field_provenance") or {})
            source = {"provider": "football_charts", "provider_match_id": fixture.provider_match_id}
            provenance.setdefault("goals_for", source)
            provenance.setdefault("goals_against", source)
            fact_rows.append({
                "match_id": match["match_id"],
                "team_id": team_id,
                "competition_id": match["competition_id"],
                "kickoff_at": match["kickoff_at"],
                "side": side,
                "goals_for": prior.get("goals_for") if prior.get("goals_for") is not None else match[f"{side}_score"],
                "goals_against": prior.get("goals_against") if prior.get("goals_against") is not None else match[f"{other_side}_score"],
                "xg_for": prior.get("xg_for"),
                "xg_against": prior.get("xg_against"),
                "statistics": prior.get("statistics") or {},
                "field_provenance": provenance,
            })
    _upsert_batches(db, "dfis_team_match_facts", fact_rows, "match_id,team_id")
    return len(match_rows), len(fact_rows)


def _advance_seeded_history_cursors(db: Any) -> None:
    """Skip the domestic history already supplied by this complete dataset."""
    for slug, _name, _minimum_count in COMPETITIONS.values():
        write_history_cursor(db, slug, COMPLETION_MONTH)


async def run_historical_seed(
    settings: Settings | None = None, *, db: Any | None = None
) -> tuple[int, int]:
    """Import the fixed CC BY dataset once; reruns are safe until the cursor commits."""
    configured = settings or get_settings()
    db = db or create_supabase_client(configured)
    if read_history_cursor(db, CURSOR_KEY, "2023-07") >= COMPLETION_MONTH:
        logger.info("Football Charts historical seed already complete version=%s", DATASET_VERSION)
        return 0, 0
    try:
        grouped = parse_dataset(await _fetch_dataset_csv())
        match_count, fact_count = _ingest_dataset(db, grouped)
    except Exception:
        logger.exception("Football Charts historical seed failed version=%s", DATASET_VERSION)
        return 0, 0
    _advance_seeded_history_cursors(db)
    write_history_cursor(db, CURSOR_KEY, COMPLETION_MONTH)
    logger.info(
        "Football Charts historical seed complete version=%s matches=%s team_facts=%s attribution=%s",
        DATASET_VERSION,
        match_count,
        fact_count,
        DATASET_ATTRIBUTION,
    )
    return match_count, fact_count


def main() -> None:
    logging.basicConfig(
        level=get_settings().log_level.upper(),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    asyncio.run(run_historical_seed())


if __name__ == "__main__":
    main()
