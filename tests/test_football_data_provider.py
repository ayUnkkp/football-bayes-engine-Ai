"""Tests for the football-data.org fixtures client."""

from datetime import date

import httpx
import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.data.providers.football_data import (
    FootballDataClient,
    FootballDataConfigurationError,
    FootballDataError,
)


def _client(handler):
    return httpx.AsyncClient(
        base_url=FootballDataClient.BASE_URL,
        transport=httpx.MockTransport(handler),
    )


@pytest.mark.asyncio
async def test_matches_sends_auth_and_date_filters():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"matches": [{"id": 71}]})

    client = _client(handler)
    settings = Settings(_env_file=None, football_data_key=SecretStr("test-token"))
    async with FootballDataClient(settings, http_client=client) as provider:
        result = await provider.matches(
            "PL", start=date(2026, 12, 1), end=date(2026, 12, 31)
        )

    assert result == [{"id": 71}]
    assert requests[0].url.path == "/v4/competitions/PL/matches"
    assert requests[0].url.params["dateFrom"] == "2026-12-01"
    assert requests[0].url.params["dateTo"] == "2026-12-31"
    assert requests[0].headers["X-Auth-Token"] == "test-token"
    await client.aclose()


@pytest.mark.asyncio
async def test_missing_key_fails_before_network_request():
    with pytest.raises(FootballDataConfigurationError, match="FOOTBALL_DATA_KEY"):
        async with FootballDataClient(Settings(_env_file=None)):
            pass


@pytest.mark.asyncio
async def test_http_errors_are_reported_without_exposing_token():
    client = _client(lambda request: httpx.Response(403))
    settings = Settings(_env_file=None, football_data_key=SecretStr("private-token"))
    async with FootballDataClient(settings, http_client=client) as provider:
        with pytest.raises(FootballDataError, match="PL") as error:
            await provider.matches("PL", start=date(2026, 1, 1), end=date(2026, 1, 2))
    assert "private-token" not in str(error.value)
    await client.aclose()


@pytest.mark.asyncio
async def test_invalid_matches_payload_is_not_silently_accepted():
    client = _client(lambda request: httpx.Response(200, json={}))
    settings = Settings(_env_file=None, football_data_key=SecretStr("test-token"))
    async with FootballDataClient(settings, http_client=client) as provider:
        with pytest.raises(FootballDataError, match="invalid matches"):
            await provider.matches("PL", start=date(2026, 1, 1), end=date(2026, 1, 2))
    await client.aclose()
