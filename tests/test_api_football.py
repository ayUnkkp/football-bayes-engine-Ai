from pydantic import SecretStr
import httpx
import pytest

from app.core.config import Settings
from app.data.providers.api_football import (
    ApiFootballClient,
    ApiFootballConfigurationError,
    ApiFootballHttpError,
    ApiFootballPayloadError,
)


def settings(key: str | None = "test-secret") -> Settings:
    return Settings(
        api_football_key=SecretStr(key) if key else None,
        api_football_base_url="https://v3.football.api-sports.io",
    )


@pytest.mark.asyncio
async def test_live_fixtures_reads_payload_and_quota_headers():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/fixtures"
        assert request.url.params["live"] == "all"
        assert request.headers["x-apisports-key"] == "test-secret"
        return httpx.Response(
            200,
            headers={
                "x-ratelimit-requests-limit": "100",
                "x-ratelimit-requests-remaining": "87",
                "X-RateLimit-Limit": "10",
                "X-RateLimit-Remaining": "8",
            },
            json={"get": "fixtures", "results": 1, "paging": {"current": 1, "total": 1},
                  "response": [{"fixture": {"id": 123}}]},
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(
        base_url="https://v3.football.api-sports.io", transport=transport
    ) as http:
        async with ApiFootballClient(settings(), http_client=http) as api:
            result = await api.live_fixtures()

    assert result.results == 1
    assert result.response[0]["fixture"]["id"] == 123
    assert result.quota.daily_remaining == 87
    assert result.quota.minute_remaining == 8


@pytest.mark.asyncio
async def test_missing_key_fails_before_network_call():
    async with httpx.AsyncClient(
        base_url="https://v3.football.api-sports.io",
        transport=httpx.MockTransport(lambda _: pytest.fail("network must not be called")),
    ) as http:
        async with ApiFootballClient(settings(None), http_client=http) as api:
            with pytest.raises(ApiFootballConfigurationError):
                await api.status()


@pytest.mark.asyncio
async def test_rate_limit_is_not_retried():
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, text="rate limit")

    async with httpx.AsyncClient(
        base_url="https://v3.football.api-sports.io",
        transport=httpx.MockTransport(handler),
    ) as http:
        async with ApiFootballClient(settings(), http_client=http) as api:
            with pytest.raises(ApiFootballHttpError) as error:
                await api.status()

    assert error.value.status_code == 429
    assert calls == 1


@pytest.mark.asyncio
async def test_provider_payload_errors_are_not_silently_accepted():
    async with httpx.AsyncClient(
        base_url="https://v3.football.api-sports.io",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, json={"errors": {"token": "invalid"}, "response": []})
        ),
    ) as http:
        async with ApiFootballClient(settings(), http_client=http) as api:
            with pytest.raises(ApiFootballPayloadError):
                await api.status()


@pytest.mark.asyncio
async def test_non_success_http_status_raises_typed_error():
    async with httpx.AsyncClient(
        base_url="https://v3.football.api-sports.io",
        transport=httpx.MockTransport(lambda _: httpx.Response(503, text="unavailable")),
    ) as http:
        async with ApiFootballClient(settings(), http_client=http) as api:
            with pytest.raises(ApiFootballHttpError) as error:
                await api.status()

    assert error.value.status_code == 503


@pytest.mark.asyncio
async def test_api_client_enforces_injected_global_budget(tmp_path):
    from app.data.budget import DailyBudgetExceeded, RequestBudgetLedger

    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"results": 0, "response": []})

    ledger = RequestBudgetLedger(tmp_path / "budget.sqlite3", daily_limit=1)
    async with httpx.AsyncClient(
        base_url="https://v3.football.api-sports.io",
        transport=httpx.MockTransport(handler),
    ) as http:
        async with ApiFootballClient(
            settings(), http_client=http, budget_ledger=ledger
        ) as api:
            await api.fixtures_for_date("2026-12-09")
            with pytest.raises(DailyBudgetExceeded):
                await api.live_fixtures()

    assert calls == 1
    assert ledger.snapshot().daily_used == 1



@pytest.mark.asyncio
async def test_leagues_reads_provider_competition_catalog():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/leagues"
        assert request.url.params["season"] == "2026"
        return httpx.Response(
            200,
            json={"results": 1, "response": [{"league": {"id": 39, "name": "Premier League"}}]},
        )

    async with httpx.AsyncClient(
        base_url="https://v3.football.api-sports.io",
        transport=httpx.MockTransport(handler),
    ) as http:
        async with ApiFootballClient(settings(), http_client=http) as api:
            result = await api.leagues(season=2026)

    assert result.results == 1
    assert result.response[0]["league"]["id"] == 39
