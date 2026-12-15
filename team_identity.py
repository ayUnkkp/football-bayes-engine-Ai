"""Stable club identity resolution for DFIS.

Raw provider names remain available on match rows. This module only supplies
model-facing canonical keys; it never fuzzy-matches unknown clubs.
"""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from typing import Any, Dict, Iterable, Mapping, Optional


def normalize_team_name(value: Any) -> str:
    raw = unicodedata.normalize("NFKD", str(value or "").strip().casefold())
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", raw).strip()


# Explicit, reviewed club-name variants. Targets use stable display names.
# Similar-looking clubs (e.g. Manchester City/United, Paris FC/PSG) are
# intentionally kept separate.
_VERIFIED_ALIAS_GROUPS = {
    "AC Milan": ("Milan", "A.C. Milan"),
    "Inter": ("Internazionale", "Inter Milan", "FC Internazionale"),
    "Athletic Club": ("Ath Bilbao", "Athletic Bilbao", "Athletic Club Bilbao"),
    "Atlético Madrid": ("Atl. Madrid", "Ath Madrid", "Atletico Madrid", "Atletico de Madrid"),
    "Borussia Mönchengladbach": ("B. Monchengladbach", "M'gladbach", "Gladbach"),
    "Brighton & Hove Albion": ("Brighton",),
    "Barcelona": ("Barça", "FC Barcelona"),
    "Bayern Munich": ("Bayern", "FC Bayern München"),
    "FC Cologne": ("FC Koln", "1. FC Köln", "Koln", "Cologne"),
    "Hamburger SV": ("Hamburg SV",),
    "Ipswich Town": ("Ipswich",),
    "Leeds United": ("Leeds",),
    "Luton Town": ("Luton",),
    "Manchester United": ("Manchester Utd", "Man United", "Man Utd"),
    "Manchester City": ("Man City",),
    "Newcastle United": ("Newcastle",),
    "Nottingham Forest": ("Nottingham", "Nott'm Forest", "Nottm Forest"),
    "Paris Saint-Germain": ("PSG", "Paris SG", "Paris Saint Germain"),
    "AEK Athens": ("PAE AEK",),
    "Feyenoord Rotterdam": ("Feyenoord",),
    "Viking FK": ("Viking",),
    "Slavia Prague": ("Slavia Praha",),
    "SC Paderborn 07": ("Paderborn",),
    "VfB Stuttgart": ("Stuttgart",),
    "Tottenham Hotspur": ("Tottenham", "Spurs"),
    "West Ham United": ("West Ham",),
    "Wolverhampton Wanderers": ("Wolves",),
    "1. FC Union Berlin": ("Union Berlin",),
    "AJ Auxerre": ("Auxerre",),
    "Real Betis": ("Betis",),
    "Borussia Dortmund": ("Dortmund",),
    "TSG Hoffenheim": ("Hoffenheim",),
    "AS Roma": ("Roma",),
    "Stade Rennais": ("Rennes",),
    "AS Monaco": ("Monaco",),
    "Bayer Leverkusen": ("Leverkusen",),
    "FC Augsburg": ("Augsburg",),
    "SC Freiburg": ("Freiburg",),
    "Eintracht Frankfurt": ("Ein Frankfurt",),
    "Rayo Vallecano": ("Vallecano",),
    "Real Sociedad": ("Sociedad",),
    "Paris Saint-Germain": ("PSG", "Paris SG", "Paris Saint Germain"),
}

_VERIFIED_ALIASES = {
    normalize_team_name(alias): canonical
    for canonical, aliases in _VERIFIED_ALIAS_GROUPS.items()
    for alias in (canonical, *aliases)
    if normalize_team_name(alias)
}


def build_team_alias_map(
    team_rows: Optional[Iterable[Mapping[str, Any]]] = None,
    alias_rows: Optional[Iterable[Mapping[str, Any]]] = None,
) -> Dict[str, str]:
    """Build normalized alias -> canonical display-name mappings.

    Database aliases are accepted only when they point to exactly one team.
    Reviewed aliases take precedence over provider spelling differences.
    """
    names_by_id = {
        str(row.get("team_id") or ""): str(row.get("canonical_name") or "").strip()
        for row in (team_rows or [])
        if row.get("team_id") and row.get("canonical_name")
    }
    candidates = defaultdict(set)
    for team_name in names_by_id.values():
        key = normalize_team_name(team_name)
        if key:
            candidates[key].add(team_name)
    for row in (alias_rows or []):
        team_name = names_by_id.get(str(row.get("team_id") or ""))
        if not team_name:
            continue
        for value in (row.get("alias"), row.get("normalized_alias")):
            key = normalize_team_name(value)
            if key:
                candidates[key].add(team_name)

    result = {
        key: next(iter(targets))
        for key, targets in candidates.items()
        if len(targets) == 1
    }
    result.update(_VERIFIED_ALIASES)
    return result


def canonical_team_name(value: Any, aliases: Optional[Mapping[str, str]] = None) -> str:
    raw = str(value or "").strip()
    key = normalize_team_name(raw)
    if not key:
        return raw
    mapping = aliases or {}
    target = mapping.get(key) or _VERIFIED_ALIASES.get(key)
    if target:
        target_key = normalize_team_name(target)
        # Resolve one additional hop, but never recurse through arbitrary cycles.
        return mapping.get(target_key) or _VERIFIED_ALIASES.get(target_key) or target
    return raw


def canonical_team_key(value: Any, aliases: Optional[Mapping[str, str]] = None) -> str:
    return normalize_team_name(canonical_team_name(value, aliases))


def merge_team_rating_rows(
    rows: Iterable[Mapping[str, Any]],
    aliases: Optional[Mapping[str, str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Coalesce spelling-split ratings using sample-count weighted means."""
    merged: Dict[str, Dict[str, Any]] = {}
    for source in rows or []:
        row = dict(source)
        raw_name = str(row.get("team_name") or "").strip()
        if not raw_name:
            continue
        name = canonical_team_name(raw_name, aliases)
        row["team_name"] = name
        previous = merged.get(name)
        if previous is None:
            merged[name] = row
            continue
        old_n = max(0, int(previous.get("matches_learned") or 0))
        new_n = max(0, int(row.get("matches_learned") or 0))
        total_n = old_n + new_n
        for field in ("attack_strength", "defense_weakness"):
            try:
                old_value = float(previous[field])
                new_value = float(row[field])
            except (KeyError, TypeError, ValueError):
                continue
            if total_n:
                previous[field] = (old_value * old_n + new_value * new_n) / total_n
        previous["matches_learned"] = total_n
        # Preserve the freshest non-empty league label for diagnostics only.
        if row.get("updated_at") and str(row["updated_at"]) >= str(previous.get("updated_at") or ""):
            for field in ("league", "updated_at"):
                if row.get(field):
                    previous[field] = row[field]
        for field in ("process_profile", "discipline_profile", "last_match_learning_context"):
            if row.get(field) and not previous.get(field):
                previous[field] = row[field]
    return merged
