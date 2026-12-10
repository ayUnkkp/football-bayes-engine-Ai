"""Persist provider competition identities and season-level coverage."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

from app.data.normalization.competitions import normalize_api_football_competition
from app.domain.competition_scope import is_core_competition


@dataclass(frozen=True, slots=True)
class CompetitionCatalogIngestionSummary:
    received: int
    imported: int
    skipped: int


class CompetitionCatalogIngestionService:
    """Upsert canonical competitions and their provider-specific identities."""

    def __init__(self, supabase_client: Any, *, provider_name: str = "api_football") -> None:
        self._db = supabase_client
        self._provider = provider_name

    def ingest_records(
        self, records: list[Mapping[str, Any]]
    ) -> CompetitionCatalogIngestionSummary:
        imported = 0
        skipped = 0
        for raw_record in records:
            try:
                seasons = normalize_api_football_competition(raw_record)
                if not seasons:
                    skipped += 1
                    continue
                for item in seasons:
                    competition = (
                        self._db.table("competitions")
                        .upsert(
                            {
                                "canonical_name": item.competition_name,
                                "season": item.season,
                                "competition_type": item.competition_type.value,
                            },
                            on_conflict="canonical_name,season",
                        )
                        .select("competition_id")
                        .execute()
                    )
                    competition_id = _required_id(
                        competition.data, "competition_id"
                    )
                    self._db.table("competition_sources").upsert(
                        {
                            "competition_id": competition_id,
                            "provider": self._provider,
                            "provider_competition_id": str(
                                item.provider_competition_id
                            ),
                            "provider_competition_name": item.competition_name,
                            "provider_country": item.competition_country,
                            "season": item.season,
                            "priority_tier": (
                                "core"
                                if is_core_competition(
                                    self._provider, item.provider_competition_id
                                )
                                else "extended"
                            ),
                            "data_tier": item.data_tier,
                            "coverage": item.coverage,
                            "raw_payload": item.raw_payload,
                            "last_synced_at": datetime.now(timezone.utc).isoformat(),
                        },
                        on_conflict="provider,provider_competition_id,season",
                    ).execute()
                    imported += 1
            except (KeyError, TypeError, ValueError):
                skipped += 1
        return CompetitionCatalogIngestionSummary(
            received=len(records), imported=imported, skipped=skipped
        )


def _required_id(rows: list[dict[str, Any]] | None, field: str) -> str:
    if not rows or not rows[0].get(field):
        raise RuntimeError(f"Supabase did not return {field} after upsert.")
    return str(rows[0][field])
