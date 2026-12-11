"""Tests for ESPN's primary and alternate scoreboard hosts."""

import logging

import httpx
import pytest

from app.data.providers.espn import ESPNClient, ESPNError


def _client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_scoreboard_uses_primary_host_when_available():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"events": [{"id": "1"}]})

    async with ESPNClient(http_client=_client(handler)) as client:
        events = await client.scoreboard("eng.1", dates="202612")

    assert events == [{"id": "1"}]
    assert len(requests) == 1
    assert requests[0].url.host == "site.api.espn.com"
    assert requests[0].url.params["dates"] == "202612"


@pytest.mark.asyncio
async def test_scoreboard_retries_alternate_host_after_primary_403(caplog):
    caplog.set_level(logging.INFO)
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.host == "site.api.espn.com":
            return httpx.Response(403)
        return httpx.Response(200, json={"events": [{"id": "2"}]})

    async with ESPNClient(http_client=_client(handler)) as client:
        events = await client.scoreboard("ita.1", dates="202703")

    assert events == [{"id": "2"}]
    assert [request.url.host for request in requests] == [
        "site.api.espn.com",
        "site.web.api.espn.com",
    ]
    assert requests[1].url.params["dates"] == "202703"
    assert "ESPN alternate host response status=200" in caplog.text


@pytest.mark.asyncio
async def test_scoreboard_raises_if_both_espn_hosts_reject_request(caplog):
    caplog.set_level(logging.INFO)
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(403)

    async with ESPNClient(http_client=_client(handler)) as client:
        with pytest.raises(ESPNError, match="scoreboard request failed"):
            await client.scoreboard("esp.1", dates="202703")

    assert len(requests) == 2
    assert requests[1].url.host == "site.web.api.espn.com"
    assert "ESPN alternate host response status=403" in caplog.text


@pytest.mark.asyncio
async def test_match_summary_uses_alternate_host_after_primary_403():
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.host == "site.api.espn.com":
            return httpx.Response(403)
        return httpx.Response(200, json={"header": {"id": "fixture-123"}})

    async with ESPNClient(http_client=_client(handler)) as client:
        result = await client.summary("eng.1", "fixture-123")

    assert result["header"]["id"] == "fixture-123"
    assert requests[-1].url.host == "site.web.api.espn.com"
    assert requests[-1].url.params["event"] == "fixture-123"
