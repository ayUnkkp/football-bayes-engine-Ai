"""Deterministic team-name normalization; no fuzzy auto-merging."""

import re
import unicodedata


_CLUB_DESIGNATORS = {"ac", "acf", "afc", "as", "bc", "cf", "fc", "sc", "ssc"}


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


def team_name_alias_candidates(value: str) -> set[str]:
    """Return exact and club-designator variants for conservative cross-source lookup."""
    original = normalize_team_name(value).split()
    bases = {" ".join(original)}
    variants = [original]
    while variants:
        words = variants.pop()
        if len(words) < 2:
            continue
        for index in (0, -1):
            if words[index] in _CLUB_DESIGNATORS:
                stripped = words[1:] if index == 0 else words[:-1]
                candidate = " ".join(stripped)
                if candidate and candidate not in bases:
                    bases.add(candidate)
                    variants.append(stripped)
    candidates = set(bases)
    for base in bases:
        for designator in _CLUB_DESIGNATORS:
            candidates.add(f"{designator} {base}")
            candidates.add(f"{base} {designator}")
    return candidates
