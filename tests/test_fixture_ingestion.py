"""Tests for idempotent fixture persistence."""

from types import SimpleNamespace
from uuid import uuid4

from app.data.ingestion.fixtures import FixtureIngestionService
from app.domain.competition_scope import is_core_competition


class MemoryQuery:
    def __init__(self, database, table):
        self.database = database
        self.table_name = table
        self.filters = {}
        self.selected = None
        self.payload = None
        self.conflict = None
        self.max_rows = None

    def select(self, fields):
        self.selected = fields.split(",")
        return self

    def eq(self, field, value):
        self.filters[field] = value
        return self

    def limit(self, value):
        self.max_rows = value
        return self

    def upsert(self, payload, on_conflict=None):
        self.payload = payload
        self.conflict = on_conflict
        return self

    def execute(self):
        rows = self.database.tables.setdefault(self.table_name, [])
        if self.payload is not None:
            incoming = self.payload if isinstance(self.payload, list) else [self.payload]
            returned = []
            for item in incoming:
                existing = next(
                    (
                        row for row in rows
                        if self.conflict
                        and all(
                            row.get(key) == item.get(key)
                            for key in self.conflict.split(",")
                        )
                    ),
                    None,
                )
                if existing is None:
                    item = dict(item)
                    if self.table_name in {"teams", "competitions"}:
                        id_field = (
                            "team_id" if self.table_name == "teams" else "competition_id"
                        )
                        item[id_field] = str(uuid4())
                    rows.append(item)
                    existing = item
                else:
                    existing.update(item)
                returned.append(existing)
            result = returned
        else:
            result = [
                row for row in rows
                if all(row.get(key) == value for key, value in self.filters.items())
            ]
        if self.max_rows is not None:
            result = result[: self.max_rows]
        if self.selected:
            result = [
                {key: row.get(key) for key in self.selected}
                for row in result
            ]
        return SimpleNamespace(data=result)


class MemorySupabase:
    def __init__(self):
        self.tables = {}

    def table(self, name):
        return MemoryQuery(self, name)


def provider_fixture():
    return {
        "fixture": {
            "id": 998877,
            "date": "2026-12-10T20:00:00+01:00",
            "status": {"short": "NS"},
        },
        "league": {
            "id": 135,
            "name": "Serie A",
            "country": "Italy",
            "season": 2026,
            "type": "League",
        },
        "teams": {
            "home": {"name": "Bologna", "country": "Italy"},
            "away": {"name": "Milan", "country": "Italy"},
        },
        "goals": {"home": None, "away": None},
    }


def test_reingesting_provider_fixture_updates_same_canonical_match():
    database = MemorySupabase()
    service = FixtureIngestionService(database)

    first = service.ingest_records([provider_fixture()])
    second = service.ingest_records([provider_fixture()])

    assert first.imported == second.imported == 1
    assert len(database.tables["teams"]) == 2
    assert len(database.tables["competitions"]) == 1
    assert len(database.tables["matches"]) == 1
    assert len(database.tables["match_sources"]) == 1
    assert database.tables["matches"][0]["status"] == "scheduled"


def test_invalid_provider_fixture_is_counted_as_skipped():
    service = FixtureIngestionService(MemorySupabase())

    result = service.ingest_records([{"unexpected": "shape"}])

    assert result.received == 1
    assert result.imported == 0
    assert result.skipped == 1


def test_competition_outside_core_group_is_still_ingested():
    database = MemorySupabase()
    service = FixtureIngestionService(database)
    payload = provider_fixture()
    payload["league"].update(
        {"id": 999, "name": "Eredivisie", "country": "Netherlands"}
    )

    result = service.ingest_records([payload])

    assert result.received == 1
    assert result.imported == 1
    assert result.skipped == 0
    assert len(database.tables["matches"]) == 1
    assert database.tables["competitions"][0]["canonical_name"] == "Eredivisie"
    assert not is_core_competition("api_football", 999)


def test_all_six_priority_competitions_are_accepted():
    database = MemorySupabase()
    service = FixtureIngestionService(database)
    core_ids = (39, 140, 135, 78, 61, 2)
    records = []
    for index, league_id in enumerate(core_ids):
        payload = provider_fixture()
        payload["fixture"]["id"] += index
        payload["league"]["id"] = league_id
        records.append(payload)

    result = service.ingest_records(records)

    assert result.received == 6
    assert result.imported == 6
    assert result.skipped == 0
    assert len(database.tables["matches"]) == 6
    assert len(database.tables["match_sources"]) == 6
    assert all(is_core_competition("api_football", item) for item in core_ids)
