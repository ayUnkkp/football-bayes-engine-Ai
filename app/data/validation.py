"""Small, reusable validation helpers for normalized match records."""

from collections.abc import Iterable

from app.domain.entities import MatchSource


def find_duplicate_provider_ids(sources: Iterable[MatchSource]) -> list[tuple[str, str]]:
    """Return duplicate (provider, provider_match_id) keys without deleting data."""
    seen: set[tuple[str, str]] = set()
    duplicates: set[tuple[str, str]] = set()
    for source in sources:
        key = (source.provider.casefold().strip(), source.provider_match_id.strip())
        if key in seen:
            duplicates.add(key)
        seen.add(key)
    return sorted(duplicates)
