"""Idempotent ingestion of normalized API-Football fixtures into Supabase."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping
from uuid import uuid4

from app.data.normalization.fixtures import NormalizedFixture, normalize_api_football_fixture
from app.data.normalization.teams import normalize_team_name, team_name_alias_candidates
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
        existing_match = None
        if source_lookup.data:
            match_id = str(source_lookup.data[0]["match_id"])
            existing_match = self._get_match(match_id)
        else:
            existing_match = self._find_cross_provider_match(
                competition_id=competition_id,
                kickoff_at=fixture.kickoff_at,
                home_team_id=home_team_id,
                away_team_id=away_team_id,
            )
            match_id = str(existing_match["match_id"]) if existing_match else str(uuid4())

        incoming_finished = fixture.status.value in {"finished", "abandoned"}
        existing_finished = existing_match and existing_match.get("status") in {
            "finished", "abandoned"
        }
        if existing_match:
            kickoff_at = (
                fixture.kickoff_at.isoformat()
                if source_lookup.data
                else existing_match.get("kickoff_at") or fixture.kickoff_at.isoformat()
            )
            status = (
                fixture.status.value
                if incoming_finished or not existing_finished
                else existing_match["status"]
            )
            home_score = (
                fixture.home_score
                if fixture.home_score is not None
                else existing_match.get("home_score")
            )
            away_score = (
                fixture.away_score
                if fixture.away_score is not None
                else existing_match.get("away_score")
            )
        else:
            kickoff_at = fixture.kickoff_at.isoformat()
            status = fixture.status.value
            home_score = fixture.home_score
            away_score = fixture.away_score

        self._db.table("matches").upsert(
            {
                "match_id": match_id,
                "competition_id": competition_id,
                "kickoff_at": kickoff_at,
                "home_team_id": home_team_id,
                "away_team_id": away_team_id,
                "home_score": home_score,
                "away_score": away_score,
                "status": status,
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

    def _get_match(self, match_id: str) -> dict[str, Any] | None:
        rows = (
            self._db.table("matches")
            .select("match_id,kickoff_at,home_score,away_score,status")
            .eq("match_id", match_id)
            .limit(1)
            .execute()
            .data
            or []
        )
        return rows[0] if rows else None

    def _find_cross_provider_match(
        self,
        *,
        competition_id: str,
        kickoff_at: datetime,
        home_team_id: str,
        away_team_id: str,
    ) -> dict[str, Any] | None:
        window_start = (kickoff_at - timedelta(hours=36)).isoformat()
        window_end = (kickoff_at + timedelta(hours=36)).isoformat()
        rows = (
            self._db.table("matches")
            .select("match_id,kickoff_at,home_team_id,away_team_id,home_score,away_score,status")
            .eq("competition_id", competition_id)
            .eq("home_team_id", home_team_id)
            .eq("away_team_id", away_team_id)
            .gte("kickoff_at", window_start)
            .lte("kickoff_at", window_end)
            .limit(10)
            .execute()
            .data
            or []
        )
        if not rows:
            return None

        def distance(row: dict[str, Any]) -> float:
            value = str(row.get("kickoff_at") or "")
            try:
                timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                return float("inf")
            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                return float("inf")
            return abs((timestamp.astimezone(timezone.utc) - kickoff_at).total_seconds())

        ranked = sorted(((distance(row), row) for row in rows), key=lambda item: item[0])
        if ranked[0][0] == float("inf") or (
            len(ranked) > 1 and ranked[0][0] == ranked[1][0]
        ):
            raise ValueError("provider fixture ambiguously matches multiple canonical matches")
        return ranked[0][1]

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

        candidate_aliases = sorted(team_name_alias_candidates(name))
        cross_source_aliases = (
            self._db.table("team_aliases")
            .select("team_id")
            .in_("normalized_alias", candidate_aliases)
            .execute()
            .data
            or []
        )
        matched_team_ids = {str(row["team_id"]) for row in cross_source_aliases if row.get("team_id")}
        if len(matched_team_ids) > 1:
            raise ValueError(
                f"team alias {name!r} matches multiple existing canonical teams"
            )
        if matched_team_ids:
            team_id = next(iter(matched_team_ids))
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
