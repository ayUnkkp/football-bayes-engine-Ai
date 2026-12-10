"""Contract tests for the anonymous public API surface."""

from fastapi.testclient import TestClient

import app.api.public as public_api
from app.main import app


client = TestClient(app)


def test_public_api_routes_are_registered() -> None:
    paths = app.openapi()["paths"]
    assert "/api/fixtures" in paths
    assert "/api/matches/{match_id}/prediction" in paths
    assert "/api/matches/{match_id}/insight" in paths
    assert "/api/teams/{team_id}/strength" in paths


def test_fixtures_limit_is_bounded_before_database_access() -> None:
    response = client.get("/api/fixtures?limit=201")
    assert response.status_code == 422


def test_fixtures_reject_naive_datetime_before_database_access() -> None:
    response = client.get("/api/fixtures?from_date=2026-12-09T12:00:00")
    assert response.status_code == 422


class FixtureQuery:
    def __init__(self, rows):
        self.rows = rows
        self.filters = {}
        self.in_filters = {}
        self.columns = None

    def select(self, columns):
        self.columns = columns.split(",")
        return self

    def in_(self, field, values):
        self.in_filters[field] = values
        return self

    def gte(self, _field, _value):
        return self

    def lte(self, _field, _value):
        return self

    def eq(self, field, value):
        self.filters[field] = value
        return self

    def order(self, _field):
        return self

    def limit(self, _value):
        return self

    def execute(self):
        rows = [
            row for row in self.rows
            if all(row.get(key) == value for key, value in self.filters.items())
            and all(row.get(key) in values for key, values in self.in_filters.items())
        ]
        if self.columns:
            rows = [{key: row.get(key) for key in self.columns} for row in rows]
        return type("Result", (), {"data": rows})()


class FixtureDatabase:
    def __init__(self):
        self.rows = {
            "matches": [{
                "match_id": "m1", "kickoff_at": "2026-12-12T15:00:00+00:00",
                "status": "scheduled", "home_score": None, "away_score": None,
                "home_team_id": "h1", "away_team_id": "a1", "competition_id": "c1",
            }],
            "teams": [
                {"team_id": "h1", "canonical_name": "Fulham"},
                {"team_id": "a1", "canonical_name": "Brentford"},
            ],
            "competitions": [{"competition_id": "c1", "canonical_name": "Premier League", "season": "2026"}],
            "competition_sources": [{
                "competition_id": "c1", "provider": "api_football",
                "last_synced_at": "2026-12-10T02:00:00+00:00",
            }],
        }

    def table(self, name):
        return FixtureQuery(self.rows[name])


def test_fixtures_join_canonical_rows_without_postgrest_relationships(monkeypatch):
    monkeypatch.setattr(public_api, "get_supabase_client", lambda: FixtureDatabase())

    response = client.get("/api/fixtures?limit=1")

    assert response.status_code == 200
    payload = response.json()
    assert payload["items"][0]["home"]["canonical_name"] == "Fulham"
    assert payload["items"][0]["away"]["canonical_name"] == "Brentford"
    assert payload["items"][0]["source"] == "api_football"
    assert payload["last_source_sync_at"] == "2026-12-10T02:00:00+00:00"
