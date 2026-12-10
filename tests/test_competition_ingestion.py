"""Tests for provider competition catalog persistence."""

from types import SimpleNamespace
from uuid import uuid4

from app.data.ingestion.competitions import CompetitionCatalogIngestionService


class MemoryQuery:
    def __init__(self, database, table):
        self.database = database
        self.table_name = table
        self.filters = {}
        self.selected = None
        self.payload = None
        self.conflict = None

    def select(self, fields):
        self.selected = fields.split(",")
        return self

    def upsert(self, payload, on_conflict=None):
        self.payload = payload
        self.conflict = on_conflict
        return self

    def execute(self):
        rows = self.database.tables.setdefault(self.table_name, [])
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
                if self.table_name == "competitions":
                    item["competition_id"] = str(uuid4())
                rows.append(item)
                existing = item
            else:
                existing.update(item)
            returned.append(existing)
        if self.selected:
            returned = [
                {key: row.get(key) for key in self.selected}
                for row in returned
            ]
        return SimpleNamespace(data=returned)


class MemorySupabase:
    def __init__(self):
        self.tables = {}

    def table(self, name):
        return MemoryQuery(self, name)


def provider_competition():
    return {
        "league": {"id": 39, "name": "Premier League", "type": "League"},
        "country": {"name": "England"},
        "seasons": [
            {
                "year": 2025,
                "coverage": {
                    "fixtures": {"events": False, "lineups": False},
                    "standings": True,
                },
            },
            {
                "year": 2026,
                "coverage": {
                    "fixtures": {
                        "events": True,
                        "lineups": True,
                        "statistics_fixtures": True,
                    },
                    "standings": True,
                },
            },
        ],
    }


def test_catalog_ingestion_persists_provider_identity_and_season_coverage():
    database = MemorySupabase()
    service = CompetitionCatalogIngestionService(database)

    result = service.ingest_records([provider_competition()])

    assert result.received == 1
    assert result.imported == 2
    assert result.skipped == 0
    assert len(database.tables["competitions"]) == 2
    assert len(database.tables["competition_sources"]) == 2
    old_season, current_season = database.tables["competition_sources"]
    assert old_season["season"] == "2025"
    assert old_season["data_tier"] == "results_only"
    assert old_season["priority_tier"] == "core"
    assert current_season["season"] == "2026"
    assert current_season["data_tier"] == "rich_match_data"
    assert current_season["coverage"]["statistics_fixtures"] is True


def test_reingesting_catalog_updates_same_provider_season_mapping():
    database = MemorySupabase()
    service = CompetitionCatalogIngestionService(database)
    payload = provider_competition()

    first = service.ingest_records([payload])
    second = service.ingest_records([payload])

    assert first.imported == second.imported == 2
    assert len(database.tables["competitions"]) == 2
    assert len(database.tables["competition_sources"]) == 2


def test_non_core_competition_is_persisted_as_extended():
    database = MemorySupabase()
    service = CompetitionCatalogIngestionService(database)
    payload = provider_competition()
    payload["league"].update({"id": 88, "name": "Eredivisie"})
    payload["country"]["name"] = "Netherlands"

    result = service.ingest_records([payload])

    assert result.imported == 2
    assert all(
        item["priority_tier"] == "extended"
        for item in database.tables["competition_sources"]
    )


def test_invalid_catalog_record_is_skipped_without_database_writes():
    database = MemorySupabase()
    service = CompetitionCatalogIngestionService(database)

    result = service.ingest_records([{"league": {}, "country": {}, "seasons": []}])

    assert result.received == 1
    assert result.imported == 0
    assert result.skipped == 1
    assert database.tables == {}
