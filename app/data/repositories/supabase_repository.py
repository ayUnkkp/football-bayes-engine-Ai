"""Small, allow-listed repository for the canonical Supabase schema."""

from typing import Any, ClassVar, Mapping, Sequence

from supabase import Client


class SupabaseRepository:
    """Persistence gateway for the five canonical tables.

    This layer intentionally contains no provider-specific ingestion logic and
    performs no automatic entity merging. Callers must resolve identities
    before writing rows.
    """

    TABLES: ClassVar[frozenset[str]] = frozenset(
        {"teams", "team_aliases", "competitions", "matches", "match_sources"}
    )

    def __init__(self, client: Client) -> None:
        self._client = client

    def list_rows(self, table: str, *, limit: int = 100) -> list[dict[str, Any]]:
        """Read rows from a canonical table, with a bounded page size."""
        self._validate_table(table)
        if not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        response = self._client.table(table).select("*").limit(limit).execute()
        return list(response.data or [])

    def upsert_rows(
        self,
        table: str,
        rows: Sequence[Mapping[str, Any]],
        *,
        on_conflict: str | None = None,
    ) -> list[dict[str, Any]]:
        """Insert or update canonical rows using an explicit conflict target."""
        self._validate_table(table)
        if not rows:
            return []
        payload = [dict(row) for row in rows]
        query = self._client.table(table).upsert(payload, on_conflict=on_conflict)
        response = query.execute()
        return list(response.data or [])

    @classmethod
    def _validate_table(cls, table: str) -> None:
        if table not in cls.TABLES:
            raise ValueError(f"Unsupported DFIS table: {table}")
