"""Lightweight adapter for ESPN's public, undocumented soccer scoreboard feed."""

from __future__ import annotations

import logging
from typing import Any

import httpx


class ESPNError(RuntimeError):
    """The ESPN scoreboard request failed or returned an unexpected payload."""


class ESPNClient:
    BASE_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer"
    FALLBACK_BASE_URL = "https://site.web.api.espn.com/apis/site/v2/sports/soccer"

    def __init__(
        self,
        *,
        timeout_seconds: float = 20.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._owns_http = http_client is None
        self._http = http_client or httpx.AsyncClient(
            base_url=self.BASE_URL,
            timeout=timeout_seconds,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/131.0.0.0 Safari/537.36"
                ),
                "Accept": "application/json, text/plain, */*",
                "Origin": "https://www.espn.com",
                "Referer": "https://www.espn.com/",
            },
        )

    async def _get(self, path: str, *, params: dict[str, str]) -> httpx.Response:
        """Retry ESPN's equivalent web API host when the primary host returns 403."""
        response = await self._http.get(f"{self.BASE_URL}/{path.lstrip('/')}", params=params)
        if response.status_code != 403:
            return response

        logger = logging.getLogger(__name__)
        logger.warning(
            "ESPN primary host returned 403; retrying alternate host path=%s", path
        )
        try:
            fallback = await self._http.get(
                f"{self.FALLBACK_BASE_URL}/{path.lstrip('/')}", params=params
            )
        except httpx.RequestError:
            logger.exception("ESPN alternate host request failed path=%s", path)
            raise
        logger.info(
            "ESPN alternate host response status=%s path=%s",
            fallback.status_code,
            path,
        )
        return fallback

    async def __aenter__(self) -> ESPNClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        if self._owns_http:
            await self._http.aclose()

    async def scoreboard(self, league_slug: str, *, dates: str | None = None) -> list[dict[str, Any]]:
        """Fetch one league scoreboard; dates accepts YYYYMM or YYYYMMDD."""
        params = {"dates": dates} if dates else {}
        try:
            response = await self._get(f"{league_slug}/scoreboard", params=params)
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ESPNError(f"ESPN scoreboard request failed for {league_slug}.") from exc
        events = payload.get("events") if isinstance(payload, dict) else None
        if not isinstance(events, list):
            raise ESPNError(f"ESPN returned an invalid scoreboard for {league_slug}.")
        return [event for event in events if isinstance(event, dict)]

    async def summary(self, league_slug: str, event_id: str | int) -> dict[str, Any]:
        """Fetch one ESPN match detail payload for field-by-field enrichment."""
        try:
            response = await self._get(
                f"{league_slug}/summary", params={"event": str(event_id)}
            )
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ESPNError(f"ESPN match summary failed for {league_slug}/{event_id}.") from exc
        if not isinstance(payload, dict):
            raise ESPNError(f"ESPN returned an invalid match summary for {league_slug}/{event_id}.")
        return payload
