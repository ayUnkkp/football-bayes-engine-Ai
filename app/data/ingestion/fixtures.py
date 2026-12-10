"""Idempotent ingestion of normalized API-Football fixtures into Supabase."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping
from uuid import uuid4

from app.data.normalization.fixtures import NormalizedFixture, normalize_api_football_fixture
from app.data.normalization.teams import normalize_team_name
from app.data.providers.api_football import ApiFootballClient


@dataclass(frozen=True, slots=True)
class FixtureIngestionSummary:
    received: int
    imported: int
    skipped: int


class FixtureIngestionService:
    """Resolve provider identities and upsert canonical DFIS fixture rows.

    Provider fixture IDs are the idempotency key. Team aliases are matched
    deterministically; the service never fuzzy-merges two club identities.
    Every valid competition returned by the configured provider is eligible
    for ingestion. Competition priority and data coverage are catalog metadata,
    not an ingestion allowlist.
    """

    def __init__(self, supabase_client: Any, *, provider_name: str = "api_football") -> None:
        self._db = supabase_client
        self._provider = provider_name

    async def ingest_date(
        self, api: ApiFootballClient, date: str, **filters: Any
    ) -> FixtureIngestionSummary:
        """Fetch one provider date batch and persist every valid fixture."""
        provider_response = await api.fixtures_for_date(date, **filters)
        return self.ingest_records(provider_response.response)

    def ingest_records(
        self, records: list[Mapping[str, Any]]
    ) -> FixtureIngestionSummary:
        skipped = 0
        normalized: list[NormalizedFixture] = []
        for raw_record in records:
            try:
                fixture = normalize_api_football_fixture(raw_record)
            except (KeyError, TypeError, ValueError):
                skipped += 1
                continue
            normalized.append(fixture)
        return self.ingest_normalized_records(
            normalized, received=len(records), skipped=skipped
        )

    def ingest_normalized_records(
        self,
        records: list[NormalizedFixture],
        *,
        received: int | None = None,
        skipped: int = 0,
    ) -> FixtureIngestionSummary:
        imported = 0
        for fixture in records:
            try:
                self._ingest_one(fixture)
            except (KeyError, TypeError, ValueError):
                skipped += 1
                continue
            imported += 1
        return FixtureIngestionSummary(
            received=received if received is not None else len(records) + skipped,
            imported=imported,
            skipped=skipped,
        )

    def _ingest_one(self, fixture: Any) -> None:
        home_team_id = self._resolve_team(
            fixture.home_team_name, fixture.home_team_country
        )
        away_team_id = self._resolve_team(
            fixture.away_team_name, fixture.away_team_country
        )
        if home_team_id == away_team_id:
            raise ValueError("provider fixture resolves both sides to the same canonical team")

        competition_response = (
            self._db.table("competitions")
            .upsert(
                {
                    "canonical_name": fixture.competition_name,
                    "season": fixture.season,
                    "competition_type": fixture.competition_type.value,
                },
                on_conflict="canonical_name,season",
            )
            .select("competition_id")
            .execute()
        )
        competition_id = _required_id(competition_response.data, "competition_id")

        provider_competition_id = str(fixture.league_id)
        self._db.table("competition_sources").upsert(
            {
                "competition_id": competition_id,
                "provider": self._provider,
                "provider_competition_id": provider_competition_id,
                "provider_competition_name": fixture.competition_name,
                "provider_country": fixture.competition_country,
                "season": fixture.season,
                "priority_tier": "core",
                "data_tier": "standard_match_data",
                "coverage": {"fixtures": True, "events": True},
                "raw_payload": {"provider": self._provider},
                "last_synced_at": datetime.now(timezone.utc).isoformat(),
            },
            on_conflict="provider,provider_competition_id,season",
        ).execute()

        source_lookup = (
            self._db.table("match_sources")
            .select("match_id")
            .eq("provider", self._provider)
            .eq("provider_match_id", fixture.provider_match_id)
            .limit(1)
            .execute()
        )
        match_id = (
            str(source_lookup.data[0]["match_id"])
            if source_lookup.data
            else str(uuid4())
        )

        self._db.table("matches").upsert(
            {
                "match_id": match_id,
                "competition_id": competition_id,
                "kickoff_at": fixture.kickoff_at.isoformat(),
                "home_team_id": home_team_id,
                "away_team_id": away_team_id,
                "home_score": fixture.home_score,
                "away_score": fixture.away_score,
                "status": fixture.status.value,
            },
            on_conflict="match_id",
        ).execute()

        self._db.table("match_sources").upsert(
            {
                "match_id": match_id,
                "provider": self._provider,
                "provider_match_id": fixture.provider_match_id,
                "raw_competition_name": fixture.competition_name,
                "raw_home_team": fixture.home_team_name,
                "raw_away_team": fixture.away_team_name,
                "last_synced_at": datetime.now(timezone.utc).isoformat(),
            },
            on_conflict="provider,provider_match_id",
        ).execute()

    def _resolve_team(self, name: str, country: str | None) -> str:
        normalized = normalize_team_name(name)
        alias = (
            self._db.table("team_aliases")
            .select("team_id")
            .eq("source", self._provider)
            .eq("normalized_alias", normalized)
            .limit(1)
            .execute()
        )
        if alias.data:
            return str(alias.data[0]["team_id"])

        team = (
            self._db.table("teams")
            .upsert(
                {"canonical_name": name, "country": country},
                on_conflict="canonical_name",
            )
            .select("team_id")
            .execute()
        )
        team_id = _required_id(team.data, "team_id")
        self._db.table("team_aliases").upsert(
            {
                "team_id": team_id,
                "alias": name,
                "normalized_alias": normalized,
                "source": self._provider,
            },
            on_conflict="source,normalized_alias",
        ).execute()
        return team_id


def _required_id(rows: list[dict[str, Any]] | None, field: str) -> str:
    if not rows or not rows[0].get(field):
        raise RuntimeError(f"Supabase did not return {field} after upsert.")
    return str(rows[0][field])
