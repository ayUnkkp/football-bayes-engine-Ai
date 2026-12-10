"""Lightweight adapter for ESPN's public, undocumented soccer scoreboard feed."""

from __future__ import annotations

from typing import Any

import httpx


class ESPNError(RuntimeError):
    """The ESPN scoreboard request failed or returned an unexpected payload."""


class ESPNClient:
    BASE_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer"

    def __init__(self, *, timeout_seconds: float = 20.0) -> None:
        self._http = httpx.AsyncClient(
            base_url=self.BASE_URL,
            timeout=timeout_seconds,
            headers={"User-Agent": "DFIS/0.1 (+public football fixtures)"},
        )

    async def __aenter__(self) -> ESPNClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self._http.aclose()

    async def scoreboard(self, league_slug: str, *, dates: str | None = None) -> list[dict[str, Any]]:
        """Fetch one league scoreboard; dates accepts YYYYMM or YYYYMMDD."""
        params = {"dates": dates} if dates else {}
        try:
            response = await self._http.get(f"/{league_slug}/scoreboard", params=params)
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ESPNError(f"ESPN scoreboard request failed for {league_slug}.") from exc
        events = payload.get("events") if isinstance(payload, dict) else None
        if not isinstance(events, list):
            raise ESPNError(f"ESPN returned an invalid scoreboard for {league_slug}.")
        return [event for event in events if isinstance(event, dict)]
