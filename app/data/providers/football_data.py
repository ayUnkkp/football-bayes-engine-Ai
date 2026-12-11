"""Client for football-data.org's free fixtures and results API."""

from __future__ import annotations

from datetime import date

import httpx

from app.core.config import Settings, get_settings


class FootballDataError(RuntimeError):
    """The football-data.org request failed or returned an invalid response."""


class FootballDataConfigurationError(FootballDataError):
    """The football-data.org API key is missing."""


class FootballDataClient:
    BASE_URL = "https://api.football-data.org/v4"

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._http = http_client
        self._owns_http = http_client is None

    async def __aenter__(self) -> FootballDataClient:
        secret = self.settings.football_data_key
        if secret is None or not secret.get_secret_value().strip():
            raise FootballDataConfigurationError("FOOTBALL_DATA_KEY is not configured.")
        if self._http is None:
            self._http = httpx.AsyncClient(
                base_url=self.BASE_URL,
                timeout=self.settings.football_data_timeout_seconds,
                headers={"X-Auth-Token": secret.get_secret_value()},
            )
        elif "X-Auth-Token" not in self._http.headers:
            self._http.headers["X-Auth-Token"] = secret.get_secret_value()
        return self

    async def __aexit__(self, *_: object) -> None:
        if self._owns_http and self._http is not None:
            await self._http.aclose()
            self._http = None

    async def matches(
        self, competition_code: str, *, start: date, end: date
    ) -> list[dict[str, object]]:
        if self._http is None:
            raise RuntimeError("Use FootballDataClient as an async context manager.")
        try:
            response = await self._http.get(
                f"/competitions/{competition_code}/matches",
                params={"dateFrom": start.isoformat(), "dateTo": end.isoformat()},
            )
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise FootballDataError(
                f"football-data.org matches request failed for {competition_code}."
            ) from exc
        matches = payload.get("matches") if isinstance(payload, dict) else None
        if not isinstance(matches, list):
            raise FootballDataError(
                f"football-data.org returned invalid matches for {competition_code}."
            )
        return [match for match in matches if isinstance(match, dict)]
