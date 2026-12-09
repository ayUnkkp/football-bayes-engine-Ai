"""Deterministic team-name normalization; no fuzzy auto-merging."""

import re
import unicodedata


def normalize_team_name(value: str) -> str:
    """Normalize a team label for alias lookup, not for identity inference.

    Accents and punctuation are normalized consistently. The function does not
    decide whether two different labels refer to the same real-world team.
    """
    if not value or not value.strip():
        raise ValueError("team name cannot be empty")
    normalized = unicodedata.normalize("NFKD", value.casefold())
    normalized = "".join(
        char for char in normalized if not unicodedata.combining(char)
    )
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    return " ".join(normalized.split())
