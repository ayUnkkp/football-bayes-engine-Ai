"""Tests for the public backend boundary and provider-client lifecycle."""

from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.core.config import Settings
from app.data.providers.api_football import ApiFootballClient
from app.main import create_app


def test_backend_provider_key_stays_server_side_and_is_not_in_public_responses(
    tmp_path,
) -> None:
    private_key = "backend-only-test-secret"
    settings = Settings(
        _env_file=None,
        api_football_key=SecretStr(private_key),
        api_budget_db_path=str(tmp_path / "budget.sqlite3"),
    )
    application = create_app(settings)

    with TestClient(application) as client:
        assert isinstance(application.state.api_football_client, ApiFootballClient)
        health_response = client.get("/health")
        openapi_response = client.get("/openapi.json")

    assert health_response.status_code == 200
    assert private_key not in health_response.text
    assert private_key not in openapi_response.text


def test_public_backend_starts_without_a_provider_key() -> None:
    application = create_app(Settings(_env_file=None))

    with TestClient(application) as client:
        assert application.state.api_football_client is None
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_public_api_cors_allows_the_github_pages_frontend() -> None:
    application = create_app(
        Settings(
            _env_file=None,
            cors_origins="https://ayunkkp.github.io,http://localhost:5173",
        )
    )

    with TestClient(application) as client:
        response = client.options(
            "/health",
            headers={
                "Origin": "https://ayunkkp.github.io",
                "Access-Control-Request-Method": "GET",
            },
        )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "https://ayunkkp.github.io"
