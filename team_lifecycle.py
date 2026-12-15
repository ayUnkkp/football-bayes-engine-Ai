"""Deterministic team identity and season-membership helpers for DFIS.

Provider identifiers are always scoped by namespace. Unknown names are kept
separate; this module deliberately contains no fuzzy or substring matching.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Mapping, Optional, Tuple

from team_identity import canonical_team_key

DOMESTIC_TIER_SLUGS = frozenset({
    "esp.1", "esp.2", "esp.3", "esp.4", "esp.5",
    "eng.1", "eng.2", "eng.3", "eng.4", "eng.5",
    "eng.6.north", "eng.6.south",
    "ita.1", "ita.2", "ita.3", "ita.4", "ita.5",
    "ger.1", "ger.2", "ger.3", "ger.4", "ger.5",
    "fra.1", "fra.2", "fra.3", "fra.4", "fra.5",
    "ned.1", "ned.2", "ned.3", "ned.4",
    "por.1", "por.2", "por.3", "por.4",
    "sco.1", "sco.2", "sco.3", "sco.4",
    "bel.1", "bel.2", "bel.3",
    "tur.1", "tur.2", "tur.3", "tur.4",
})


def provider_identity_cache_key(provider: Any, namespace: Any, external_id: Any) -> str:
    """Return a namespaced provider key; numeric IDs are never global."""
    parts = (
        str(provider or "").strip().casefold(),
        str(namespace or "").strip().casefold(),
        str(external_id or "").strip(),
    )
    if not all(parts):
        return ""
    return "\x1f".join(parts)


def is_domestic_tier_slug(namespace: Any) -> bool:
    return str(namespace or "").strip().casefold() in DOMESTIC_TIER_SLUGS


def football_season_window(value: Any) -> Tuple[str, date, date]:
    """Return the European season key and inclusive calendar bounds."""
    if isinstance(value, datetime):
        day = value.date()
    elif isinstance(value, date):
        day = value
    else:
        raw = str(value or "").strip()
        if not raw:
            raise ValueError("A kickoff date is required")
        day = datetime.fromisoformat(raw.replace("Z", "+00:00")).date()

    start_year = day.year if day.month >= 7 else day.year - 1
    end_year = start_year + 1
    return (
        f"{start_year}/{str(end_year)[-2:]}",
        date(start_year, 7, 1),
        date(end_year, 6, 30),
    )


def observed_name_matches_identity(
    observed_name: Any,
    canonical_name: Any,
    aliases: Optional[Mapping[str, str]] = None,
) -> bool:
    """Accept an exact or explicitly approved alias match; otherwise fail closed."""
    observed = str(observed_name or "").strip()
    canonical = str(canonical_name or "").strip()
    if not observed or not canonical:
        return False
    return canonical_team_key(observed, aliases) == canonical_team_key(canonical, aliases)
