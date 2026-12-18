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
    "fra.national1", "fra.national2_2026", "fra.6", "fra.7",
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



def scheduled_fixture_team_payloads(event_records: Any) -> list[dict]:
    """Extract namespaced home/away provider teams from scoreboard event rows.

    This is metadata-only input for the identity registry. It does not infer a
    team's strength or treat a cup/UEFA competition as domestic-tier evidence.
    """
    fixtures: list[dict] = []
    for item in event_records or []:
        if not isinstance(item, Mapping):
            continue
        namespace = str(item.get("league_slug") or "").strip()
        event = item.get("event") or {}
        if not namespace or not isinstance(event, Mapping):
            continue
        competitions = event.get("competitions") or []
        if not isinstance(competitions, list) or not competitions:
            continue
        competition = competitions[0] if isinstance(competitions[0], Mapping) else {}
        competitors = competition.get("competitors") or []
        if not isinstance(competitors, list) or len(competitors) < 2:
            continue

        valid = []
        for candidate in competitors:
            if not isinstance(candidate, Mapping):
                continue
            team = candidate.get("team") or {}
            if not isinstance(team, Mapping):
                continue
            provider_id = str(team.get("id") or "").strip()
            display_name = str(team.get("displayName") or team.get("name") or "").strip()
            if provider_id and display_name:
                valid.append((candidate, dict(team)))

        if len(valid) < 2:
            continue
        home = next((row for row in valid if str(row[0].get("homeAway") or "").lower() == "home"), None)
        away = next((row for row in valid if str(row[0].get("homeAway") or "").lower() == "away"), None)
        if home is None or away is None or home is away:
            home, away = valid[0], valid[1]
        if str(home[1].get("id")) == str(away[1].get("id")):
            continue

        state = item.get("state") or {}
        kickoff_at = event.get("date") or competition.get("date") or (
            state.get("match_date") if isinstance(state, Mapping) else None
        )
        if not kickoff_at:
            continue
        state_match_id = str(state.get("match_id") or "") if isinstance(state, Mapping) else ""
        home_team_payload = dict(home[1])
        away_team_payload = dict(away[1])
        # Some ESPN scoreboards expose crest metadata on the competitor rather than
        # inside its nested team object. Copy only image fields; identity stays unchanged.
        for image_key in ("logo", "logos", "images"):
            if not home_team_payload.get(image_key) and home[0].get(image_key):
                home_team_payload[image_key] = home[0][image_key]
            if not away_team_payload.get(image_key) and away[0].get(image_key):
                away_team_payload[image_key] = away[0][image_key]
        fixtures.append({
            "match_id": state_match_id,
            "namespace": namespace,
            "home_team_payload": home_team_payload,
            "away_team_payload": away_team_payload,
            "kickoff_at": kickoff_at,
        })
    return fixtures
