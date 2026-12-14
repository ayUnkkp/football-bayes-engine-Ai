"""Helpers for building complete, competition-aware pre-match form windows."""
from __future__ import annotations

import re
import unicodedata
from datetime import datetime
from typing import Any, Optional, Tuple


# Only list domestic competitions whose ESPN schedule namespaces are documented.
# Some third-tier leagues are not exposed by ESPN; do not probe guessed slugs.
DOMESTIC_SCHEDULE_SLUGS = {
    "esp": ("esp.1", "esp.2", "esp.3"),
    "eng": ("eng.1", "eng.2", "eng.3", "eng.4", "eng.5"),
    "ita": ("ita.1", "ita.2"),
    "ger": ("ger.1", "ger.2"),
    "fra": ("fra.1", "fra.2"),
}

MAJOR_DOMESTIC_TOP_FLIGHTS = ("eng.1", "esp.1", "ita.1", "ger.1", "fra.1")

SCHEDULE_SLUG_TO_ELO_LEAGUE = {
    "esp.1": "la liga",
    "esp.2": "segunda division",
    "esp.3": "primera federacion",
    "eng.1": "premier league",
    "eng.2": "championship",
    "eng.3": "league one",
    "eng.4": "league two",
    "eng.5": "national league",
    "ita.1": "serie a",
    "ita.2": "serie b",
    "ita.3": "serie c",
    "ger.1": "bundesliga",
    "ger.2": "2 bundesliga",
    "ger.3": "3 liga",
    "fra.1": "ligue 1",
    "fra.2": "ligue 2",
    "fra.3": "national",
}

_COMPETITION_LABELS = {
    "la liga": "esp.1", "spanish la liga": "esp.1", "primera division": "esp.1",
    "laliga": "esp.1", "laliga ea sports": "esp.1", "laliga santander": "esp.1",
    "spanish laliga": "esp.1", "西甲": "esp.1",
    "segunda division": "esp.2", "la liga 2": "esp.2", "laliga 2": "esp.2",
    "laliga hypermotion": "esp.2", "西乙": "esp.2",
    "primera federacion": "esp.3", "primera rfef": "esp.3",
    "primera division rfef": "esp.3", "primera division rfef group": "esp.3",
    "西班牙第三级": "esp.3",
    "copa del rey": "esp.copa_del_rey", "国王杯": "esp.copa_del_rey",
    "premier league": "eng.1", "english premier league": "eng.1",
    "championship": "eng.2", "league one": "eng.3", "league two": "eng.4",
    "fa cup": "eng.fa", "english fa cup": "eng.fa",
    "serie a": "ita.1", "serie b": "ita.2", "serie c": "ita.3",
    "coppa italia": "ita.coppa_italia", "意大利杯": "ita.coppa_italia",
    "bundesliga": "ger.1", "2 bundesliga": "ger.2", "3 liga": "ger.3",
    "dfb pokal": "ger.dfb_pokal",
    "ligue 1": "fra.1", "ligue 2": "fra.2", "national": "fra.3",
    "coupe de france": "fra.coupe_de_france",
    "champions league": "uefa.champions", "uefa champions league": "uefa.champions", "欧冠": "uefa.champions",
    "europa league": "uefa.europa", "uefa europa league": "uefa.europa", "欧联": "uefa.europa",
}



# ESPN may return a single group by default for multi-group leagues. Query each
# known group only after the default roster misses the requested club.
ESPN_TEAM_GROUP_PROBES = {
    "esp.3": (1, 2),  # Primera Federación: Group 1 and Group 2
}


def espn_team_lookup_query_variants(league_slug: str) -> list[str]:
    """Return bounded ESPN /teams query variants for grouped competitions."""
    variants = ["limit=500"]
    for group in ESPN_TEAM_GROUP_PROBES.get(str(league_slug or "").strip(), ()):
        variants.append(f"limit=500&group={int(group)}")
    return variants


def _normalise_label(value: Any) -> str:
    raw = unicodedata.normalize("NFKD", str(value or "").strip().casefold())
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", raw).strip()


def resolve_espn_team_id_from_payload(payload: Any, team_name: str) -> str:
    """Resolve a team ID across ESPN's nested leagues, groups and team lists.

    ESPN can wrap team collections differently between competition namespaces.
    Walk the complete payload instead of assuming sports[0].leagues[0].teams.
    Exact normalized names are preferred; a conservative substring fallback
    handles provider display-name suffixes without relying on team order.
    """
    target = _normalise_label(team_name)
    if not target:
        return ""

    candidates = []
    seen_ids = set()

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            team = node.get("team") if isinstance(node.get("team"), dict) else node
            if isinstance(team, dict):
                team_id = str(team.get("id") or "").strip()
                display = str(team.get("displayName") or team.get("name") or "").strip()
                if team_id and display and team_id not in seen_ids:
                    seen_ids.add(team_id)
                    names = {
                        _normalise_label(display),
                        _normalise_label(team.get("shortDisplayName")),
                        _normalise_label(team.get("abbreviation")),
                        _normalise_label(team.get("nickname")),
                        _normalise_label(team.get("location")),
                    }
                    candidates.append((team_id, display, {x for x in names if x}))
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(payload)
    if not candidates:
        return ""

    for team_id, _, names in candidates:
        if target in names:
            return team_id

    # Provider suffixes such as "CE Europa FC" are allowed, but choose the
    # closest normalized display name rather than the first partial match.
    partial = []
    for team_id, display, names in candidates:
        for candidate_name in names:
            if len(target) >= 5 and (target in candidate_name or candidate_name in target):
                partial.append((abs(len(candidate_name) - len(target)), len(candidate_name), team_id, display))
    if not partial:
        return ""
    partial.sort()
    return partial[0][2]


def related_recent_schedule_slugs(target_slug: str) -> list[str]:
    """Return the target competition, its domestic tiers, and major UEFA cups."""
    target = str(target_slug or "").strip()
    if not target or target == "db_fallback":
        return []
    country = target.split(".", 1)[0]
    if country == "uefa":
        # European fixtures can involve clubs from several domestic leagues.
        # Check the major top flights without sweeping every global competition.
        domestic = MAJOR_DOMESTIC_TOP_FLIGHTS
    else:
        domestic = DOMESTIC_SCHEDULE_SLUGS.get(country, ())
    ordered = [target, *domestic, "uefa.champions", "uefa.europa"]
    return list(dict.fromkeys(x for x in ordered if x))


def elo_league_for_schedule_slug(slug: str) -> Optional[str]:
    return SCHEDULE_SLUG_TO_ELO_LEAGUE.get(str(slug or "").strip())


def competition_slug_from_label(label: Any) -> Optional[str]:
    """Map known provider competition labels; unknown labels remain unclassified."""
    key = _normalise_label(label)
    if key in _COMPETITION_LABELS:
        return _COMPETITION_LABELS[key]
    # Provider variants often add a country prefix or season suffix.
    for phrase, slug in sorted(_COMPETITION_LABELS.items(), key=lambda item: len(item[0]), reverse=True):
        if len(phrase) >= 5 and phrase in key:
            return slug
    return None



def schedule_event_competition_slug(
    event: Any,
    fallback_slug: str = "",
) -> Tuple[str, str]:
    """Resolve the actual competition for an event in ESPN's all-team schedule.

    ESPN's /soccer/all/teams/{id}/schedule endpoint places the event's
    competition in season.name. Unknown labels remain explicitly unclassified
    and fall back to the requested schedule namespace.
    """
    if not isinstance(event, dict):
        return str(fallback_slug or ""), ""
    season = event.get("season")
    candidates = []
    if isinstance(season, dict):
        candidates.extend((
            season.get("name"),
            season.get("displayName"),
            season.get("shortName"),
        ))
    candidates.extend((
        event.get("seasonName"),
        event.get("competitionName"),
        event.get("leagueName"),
        event.get("tournamentName"),
        event.get("seriesName"),
    ))

    # ESPN's all-team schedule sometimes puts the competition label on the
    # competition object rather than on event.season. Traverse only semantic
    # competition/league containers; never infer a league from team or venue names.
    def collect_competition_labels(node: Any, depth: int = 0) -> None:
        if depth > 5:
            return
        if isinstance(node, dict):
            for key, value in node.items():
                key_norm = str(key or "").casefold()
                if key_norm in {"competition", "competitions", "league", "series", "tournament"}:
                    if isinstance(value, dict):
                        candidates.extend((
                            value.get("name"), value.get("displayName"),
                            value.get("shortName"), value.get("abbreviation"),
                        ))
                    elif isinstance(value, list):
                        for item in value:
                            if isinstance(item, dict):
                                candidates.extend((
                                    item.get("name"), item.get("displayName"),
                                    item.get("shortName"), item.get("abbreviation"),
                                ))
                    elif isinstance(value, str):
                        candidates.append(value)
                    collect_competition_labels(value, depth + 1)
                elif isinstance(value, (dict, list)):
                    collect_competition_labels(value, depth + 1)
        elif isinstance(node, list):
            for item in node:
                collect_competition_labels(item, depth + 1)

    collect_competition_labels(event.get("competitions") or [])
    collect_competition_labels(event.get("league"))
    collect_competition_labels(event.get("competition"))
    for raw in candidates:
        label = str(raw or "").strip()
        if not label:
            continue
        slug = competition_slug_from_label(label)
        if slug:
            return slug, label
    return str(fallback_slug or ""), ""


def recent_fixture_key(
    match_dt: datetime,
    opponent_name: Any,
    goals_for: Any,
    goals_against: Any,
) -> Tuple[str, str, int, int]:
    """Stable identity for the same team fixture from different data providers."""
    from global_elo import normalize_team_key

    return (
        match_dt.date().isoformat(),
        normalize_team_key(opponent_name),
        int(goals_for),
        int(goals_against),
    )


def recent_competition_weight(target_slug: str, event_slug: str) -> float:
    """Keep same-competition form strongest; retain domestic cross-tier evidence."""
    target = str(target_slug or "")
    event = str(event_slug or "")
    if event and event == target:
        return 1.18
    target_country = target.split(".", 1)[0] if "." in target else ""
    event_country = event.split(".", 1)[0] if "." in event else ""
    if target_country and event_country and target_country == event_country:
        return 1.0
    return 0.88


def is_recent_domestic_assignment_fresh(
    match_dt: datetime,
    target_dt: datetime,
    max_age_days: int = 180,
) -> bool:
    """Only treat a schedule's last domestic competition as current when recent."""
    age_days = (target_dt - match_dt).total_seconds() / 86400.0
    return 0.0 <= age_days <= max(1, int(max_age_days))
