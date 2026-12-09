"""Contract tests for the anonymous public API surface."""

from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_public_api_routes_are_registered() -> None:
    paths = app.openapi()["paths"]
    assert "/api/fixtures" in paths
    assert "/api/matches/{match_id}/prediction" in paths
    assert "/api/teams/{team_id}/strength" in paths


def test_fixtures_limit_is_bounded_before_database_access() -> None:
    response = client.get("/api/fixtures?limit=201")
    assert response.status_code == 422


def test_fixtures_reject_naive_datetime_before_database_access() -> None:
    response = client.get("/api/fixtures?from_date=2026-12-09T12:00:00")
    assert response.status_code == 422
