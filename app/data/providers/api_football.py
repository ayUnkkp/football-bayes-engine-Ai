"""API-Football HTTP adapter.

The adapter is deliberately provider-facing only: persistence, quota reservation,
scheduling and domain normalization belong to separate layers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from app.core.config import Settings, get_settings
from app.data.budget import RequestBudgetLedger


@dataclass(frozen=True, slots=True)
class ApiFootballQuota:
    daily_limit: int | None = None
    daily_remaining: int | None = None
    minute_limit: int | None = None
    minute_remaining: int | None = None


@dataclass(frozen=True, slots=True)
class ApiFootballResponse:
    endpoint: str
    parameters: dict[str, Any]
    results: int
    paging: dict[str, Any]
    response: list[Any]
    quota: ApiFootballQuota


class ApiFootballError(RuntimeError):
    """Base error for API-Football failures."""


class ApiFootballConfigurationError(ApiFootballError):
    """Raised when the API key is not configured."""


class ApiFootballHttpError(ApiFootballError):
    """Raised for non-success HTTP responses."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        super().__init__(f"API-Football HTTP {status_code}: {message}")


class ApiFootballPayloadError(ApiFootballError):
    """Raised when the provider returns an invalid or unsuccessful payload."""


class ApiFootballClient:
    """Small async client for API-Football v3 GET endpoints."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        budget_ledger: RequestBudgetLedger | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.budget_ledger = budget_ledger or RequestBudgetLedger(
            self.settings.api_budget_db_path,
            daily_limit=self.settings.api_daily_request_budget,
            minute_limit=self.settings.api_minute_request_limit,
        )
        self._http = http_client
        self._owns_http = http_client is None

    async def __aenter__(self) -> ApiFootballClient:
        if self._http is None:
            self._http = httpx.AsyncClient(
                base_url=self.settings.api_football_base_url.rstrip("/"),
                timeout=self.settings.api_football_timeout_seconds,
                headers=self._headers(),
            )
        return self

    async def __aexit__(self, *_: object) -> None:
        if self._owns_http and self._http is not None:
            await self._http.aclose()
            self._http = None

    def _headers(self) -> dict[str, str]:
        secret = self.settings.api_football_key
        if secret is None or not secret.get_secret_value().strip():
            raise ApiFootballConfigurationError(
                "API_FOOTBALL_KEY is missing. Add it to the backend .env file."
            )
        return {"x-apisports-key": secret.get_secret_value()}

    async def get(
        self, endpoint: str, params: dict[str, Any] | None = None
    ) -> ApiFootballResponse:
        if self._http is None:
            raise RuntimeError("Use ApiFootballClient as an async context manager.")
        normalized_endpoint = endpoint.lstrip("/")
        headers = self._headers()
        reservation = None
        # API-Football documents the status endpoint as quota-free.
        if normalized_endpoint.casefold() != "status":
            reservation = self.budget_ledger.reserve(normalized_endpoint)
            self.budget_ledger.mark_dispatched(reservation)
        response = await self._http.get(
            f"/{normalized_endpoint}", params=params or {}, headers=headers
        )
        if response.status_code == 429:
            raise ApiFootballHttpError(429, "Rate limit reached; request was not retried.")
        if not response.is_success:
            raise ApiFootballHttpError(response.status_code, response.text[:500])
        try:
            payload = response.json()
        except ValueError as exc:
            raise ApiFootballPayloadError("Provider returned invalid JSON.") from exc
        if not isinstance(payload, dict):
            raise ApiFootballPayloadError("Provider payload must be a JSON object.")
        errors = payload.get("errors")
        if errors:
            raise ApiFootballPayloadError(f"Provider rejected request: {errors}")
        items = payload.get("response", [])
        if not isinstance(items, list):
            raise ApiFootballPayloadError("Provider response field must be a list.")
        return ApiFootballResponse(
            endpoint=str(payload.get("get", endpoint)),
            parameters=dict(payload.get("parameters") or {}),
            results=int(payload.get("results", len(items))),
            paging=dict(payload.get("paging") or {}),
            response=items,
            quota=ApiFootballQuota(
                daily_limit=_header_int(response, "x-ratelimit-requests-limit"),
                daily_remaining=_header_int(response, "x-ratelimit-requests-remaining"),
                minute_limit=_header_int(response, "x-ratelimit-limit"),
                minute_remaining=_header_int(response, "x-ratelimit-remaining"),
            ),
        )

    async def status(self) -> ApiFootballResponse:
        """Read account and quota status; provider documents this call as quota-free."""
        return await self.get("status")

    async def leagues(self, **filters: Any) -> ApiFootballResponse:
        """Fetch the provider competition catalog and season-specific coverage metadata."""
        return await self.get("leagues", filters)

    async def fixtures(self, **filters: Any) -> ApiFootballResponse:
        """Fetch fixtures using provider filters (date, league, season, ids, live, etc.)."""
        return await self.get("fixtures", filters)

    async def fixtures_for_date(self, date: str, **filters: Any) -> ApiFootballResponse:
        return await self.fixtures(date=date, **filters)

    async def live_fixtures(self) -> ApiFootballResponse:
        """Fetch all currently live fixtures in one provider request."""
        return await self.fixtures(live="all")

    async def fixture_statistics(self, fixture_id: str | int) -> ApiFootballResponse:
        """Fetch statistics for a single already-matched fixture."""
        return await self.get("fixtures/statistics", {"fixture": fixture_id})

    async def fixture_players(self, fixture_id: str | int) -> ApiFootballResponse:
        """Fetch ratings/lineups for a single already-matched fixture."""
        return await self.get("fixtures/players", {"fixture": fixture_id})


def _header_int(response: httpx.Response, name: str) -> int | None:
    value = response.headers.get(name)
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None
