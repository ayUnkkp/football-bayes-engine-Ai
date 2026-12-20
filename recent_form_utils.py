"""Helpers for building complete, competition-aware pre-match form windows."""
from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime
from typing import Any, Optional, Tuple

from team_identity import canonical_team_key


# Only list domestic competitions whose ESPN schedule namespaces are documented.
# Some third-tier leagues are not exposed by ESPN; do not probe guessed slugs.
DOMESTIC_SCHEDULE_SLUGS = {
    "esp": ("esp.1", "esp.2", "esp.3"),
    "eng": ("eng.1", "eng.2", "eng.3", "eng.4", "eng.5"),
    "ita": ("ita.1", "ita.2"),
    "ger": ("ger.1", "ger.2"),
    # Ligue 3 is the documented 2026/27 French third-tier schedule.
    # Including it lets cup and UEFA fixtures resolve current Ligue 3 clubs
    # instead of treating them as anonymous cup-only teams.
    "fra": ("fra.1", "fra.2", "fra.3"),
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
    # Current 2026/27 French division labels after the Ligue 3 reorganization.
    # These are classification-only IDs sourced from actual competition labels
    # and are not added to the live schedule polling list.
    "fra.national1": "national 1",
    "fra.national2_2026": "national 2 2026-27",
    "fra.6": "regional 1",
    "fra.7": "regional 2",
    # Classification-only IDs below are resolved from ESPN's all-team schedule
    # (or stored competition labels). They are not added to live polling lists.
    "esp.4": "segunda federacion",
    "esp.5": "tercera federacion",
    "eng.6.north": "national league north",
    "eng.6.south": "national league south",
    "ita.4": "serie d",
    "ita.5": "eccellenza",
    "ger.4": "regionalliga",
    "ger.5": "oberliga",
    "fra.4": "national 2",
    "fra.5": "national 3",
    "den.1": "superliga",
    "ned.1": "eredivisie",
    "ned.2": "eerste divisie",
    "ned.3": "tweede divisie",
    "ned.4": "derde divisie",
    "por.1": "primeira liga",
    "por.2": "liga portugal 2",
    "por.3": "liga 3",
    "por.4": "campeonato de portugal",
    "sco.1": "scottish premiership",
    "sco.2": "scottish championship",
    "sco.3": "scottish league one",
    "sco.4": "scottish league two",
    "bel.1": "pro league",
    "bel.2": "challenger pro league",
    "bel.3": "belgian national division 1",
    "tur.1": "super lig",
    "tur.2": "tff 1 lig",
    "tur.3": "tff 2 lig",
    "tur.4": "tff 3 lig",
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
    "segunda federacion": "esp.4", "segunda rfef": "esp.4",
    "segunda division rfef": "esp.4",
    "tercera federacion": "esp.5", "tercera rfef": "esp.5",
    "tercera division rfef": "esp.5",
    "copa del rey": "esp.copa_del_rey", "国王杯": "esp.copa_del_rey",
    "premier league": "eng.1", "english premier league": "eng.1",
    "championship": "eng.2", "league one": "eng.3", "league two": "eng.4",
    "fa cup": "eng.fa", "english fa cup": "eng.fa",
    "efl cup": "eng.efl_cup", "carabao cup": "eng.efl_cup",
    "english football league cup": "eng.efl_cup", "english league cup": "eng.efl_cup",
    "league cup": "eng.efl_cup",
    "serie a": "ita.1", "serie b": "ita.2", "serie c": "ita.3",
    "coppa italia": "ita.coppa_italia", "意大利杯": "ita.coppa_italia",
    "bundesliga": "ger.1", "2 bundesliga": "ger.2", "3 liga": "ger.3",
    "dfb pokal": "ger.dfb_pokal",
    "ligue 1": "fra.1", "ligue 2": "fra.2",
    "ligue 3": "fra.3", "championnat national": "fra.3", "national": "fra.3",
    # National 1 is the 2026/27 continuation of the former National 2 level.
    # Keep it distinct from Ligue 3 while mapping both current National 1/2
    # labels to the same fourth-tier position where provider naming differs.
    "coupe de france": "fra.coupe_de_france",
    # Lower divisions are recognized from the all-team schedule's actual
    # competition name, even when ESPN does not expose a dedicated schedule
    # namespace for that tier.
    "regional 1": "fra.6", "r1": "fra.6",
    "regional 2": "fra.7", "r2": "fra.7",
    "national league north": "eng.6.north",
    "national league south": "eng.6.south",
    "serie d": "ita.4", "eccellenza": "ita.5",
    "regionalliga": "ger.4", "oberliga": "ger.5",
    "national 3": "fra.5", "championnat national 3": "fra.5",
    "eredivisie": "ned.1", "eerste divisie": "ned.2",
    "keuken kampioen divisie": "ned.2", "tweede divisie": "ned.3",
    "derde divisie": "ned.4",
    "primeira liga": "por.1", "liga portugal": "por.1",
    "liga portugal 2": "por.2", "segunda liga": "por.2",
    "liga 3": "por.3", "campeonato de portugal": "por.4",
    "scottish premiership": "sco.1", "scottish championship": "sco.2",
    "scottish league one": "sco.3", "scottish league two": "sco.4",
    "pro league": "bel.1", "jupiler pro league": "bel.1",
    "challenger pro league": "bel.2",
    "belgian national division 1": "bel.3", "eerst nationale": "bel.3",
    "super lig": "tur.1", "tff 1 lig": "tur.2",
    "tff 2 lig": "tur.3", "tff 3 lig": "tur.4",
    "champions league": "uefa.champions", "uefa champions league": "uefa.champions", "欧冠": "uefa.champions",
    "europa league": "uefa.europa", "uefa europa league": "uefa.europa", "欧联": "uefa.europa",
}



# ESPN may return a single group by default for multi-group leagues. Query each
# known group only after the default roster misses the requested club.
ESPN_TEAM_GROUP_PROBES = {
    "esp.3": (1, 2),  # Primera Federación: Group 1 and Group 2
}




def _normalise_label(value: Any) -> str:
    raw = unicodedata.normalize("NFKD", str(value or "").strip().casefold())
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", raw).strip()


# Verified 2026/27 Spanish current-division roster fallback.
# This is competition-membership metadata only, not a team-strength rating.
# The list must be refreshed when the 2027/28 official divisions are published.
_CURRENT_SEASON_START = date(2026, 7, 1)
_CURRENT_SEASON_END = date(2027, 6, 30)
_CURRENT_SEASON_TEAM_LEAGUES = {}


def _register_current_season_teams(league: str, names: tuple[str, ...]) -> None:
    for name in names:
        key = _normalise_label(name)
        if key:
            _CURRENT_SEASON_TEAM_LEAGUES[key] = league


_register_current_season_teams("la liga", (
    "Barcelona", "FC Barcelona", "Real Madrid", "Atletico Madrid",
    "Atletico de Madrid", "Atletico Madrid CF", "Real Betis", "Sevilla",
    "Sevilla FC", "Real Sociedad", "Athletic Club", "Athletic Bilbao",
    "Villarreal", "Villarreal CF", "Deportivo Alaves", "Alaves",
    "Racing Club", "Racing Santander", "CA Osasuna", "Osasuna",
    "RC Deportivo", "Deportivo La Coruna", "Rayo Vallecano",
    "RCD Espanyol", "Espanyol", "Valencia", "Valencia CF",
    "Celta", "Celta Vigo", "Levante", "Levante UD", "Getafe",
    "Getafe CF", "Elche", "Elche CF", "Malaga", "Malaga CF",
    "Malaga Club de Futbol",
))

_register_current_season_teams("primera federacion", (
    # Group 1 — official 2026/27 RFEF composition.
    "AD Merida", "Arenas Club", "Athletic Club B", "Athletic Bilbao B",
    "Barakaldo CF", "CD Coria", "CD Extremadura", "CD Lugo",
    "CD Mirandes", "CP Cacereno", "CyD Leonesa", "Cultural Leonesa",
    "Pontevedra CF", "Racing Club Ferrol", "Racing de Ferrol",
    "RC Deportivo Fabril", "Deportivo Fabril", "Real Aviles Industrial",
    "Real Union Club", "SD Ponferradina", "UD Logrones",
    "UD Ourense", "Unionistas de Salamanca CF", "Unionistas CF",
    "Zamora CF",
    # Group 2 — official 2026/27 RFEF composition.
    "AD Alcorcon", "Aguilas FC", "Algeciras CF", "Antequera CCF",
    "Antequera CF", "Atletico Madrileno", "CD Teruel", "CE Europa",
    "Club Esportiu Europa", "CE Europa FC", "CF Rayo Majadahonda",
    "FC Cartagena", "Gimnastic de Tarragona", "Gimnastic Tarragona",
    "Hercules de Alicante CF", "Hercules CF", "Juventud de Torremolinos CF",
    "Juventud Torremolinos CF", "Real Jaen CF", "Real Madrid Castilla",
    "Real Murcia CF", "Real Zaragoza", "SD Huesca", "UD Ibiza",
    "UE Sant Andreu", "Villarreal CF B", "Villarreal B",
))

# Verified current-season entry: Real Ávila competes in Segunda Federación
# (Grupo 5) in 2026/27. This explicit registry entry prevents an unrelated
# /all schedule event from assigning it another country's top division.
_register_current_season_teams("segunda federacion", (
    # Confirmed 2026/27 Segunda Federación clubs appearing in the Copa del Rey
    # round-of-32 cross-tier fixtures. Keep every provider/club display variant
    # under the same dated competition-membership assignment.
    "Arosa", "Arosa SC", "Arosa Sociedad Cultural",
    "Reus FC Reddis", "Reus Reddis",
    "Real Avila", "Real Ávila", "Real Avila CF", "Real Ávila CF",
    "Real Avila Club de Futbol", "Real Ávila Club de Fútbol",
))

# Current 2026/27 French divisions. Ligue 3 is the third tier; National 1
# and National 2 labels in the current feeds refer to the fourth tier after the
# 2026 restructuring. These are membership classifications, not strength scores.
_register_current_season_teams("national", (
    # Official 2026/27 FFF Ligue 3 participant list (third tier).
    # These are dated division memberships, not strength scores.
    "Amiens SC", "SC Aubagne Air Bel", "Aubagne Air Bel",
    "SC Bastia", "Football Bourg-en-Bresse Peronnas 01",
    "Bourg-en-Bresse Peronnas", "SM Caen", "AS Cannes", "Cannes",
    "US Concarneau", "Concarneau", "FC Fleury 91", "Fleury 91",
    "VFC La-Roche-sur-Yon", "La Roche-sur-Yon", "Le Puy-en-Velay FC",
    "Le Puy", "US Orleans LF", "US Orleans", "Paris 13 Atletico",
    "Quevilly Rouen Metropole", "Quevilly-Rouen Metropole", "QRM",
    "FC Rouen 1899", "FC Rouen", "Rouen", "US Thionville Lusitanos",
    "Thionville Lusitanos", "Valenciennes FC", "Valenciennes",
    "FC Versailles", "Versailles 78", "FC Versailles 78",
    "Football Club de Versailles", "Football Club de Versailles 78",
    "FC Villefranche-Beaujolais", "Villefranche Beaujolais",
))
_register_current_season_teams("national 1", (
    "Nîmes", "Nimes", "Nîmes Olympique", "Nimes Olympique",
    "Aviron Bayonnais", "Aviron Bayonnais FC", "Bayonne",
))
_register_current_season_teams("national 2 2026-27", (
    # Official 2026/27 National 2 (fifth-tier) fixtures and club sources.
    "CA Pontarlier", "Pontarlier CA", "Pontarlier",
    "Anglet Genets", "Les Genets d'Anglet Football",
    "Les Genêts d'Anglet Football", "Genets Anglet",
    "Riviera", "Riviera FC",
    "Racing Besancon", "Racing Besançon", "Racing Club Franc-Comtois Besancon",
    "Racing Club Franc-Comtois Besançon",
    # Other clubs in the published 2026/27 National 2 Group F calendar.
    "ASPTT Dijon", "FC d'Annecy", "Annecy FC", "Chalon FC", "Dijon FCO",
    "Jura Dolois Football", "Vesoul FC", "Macon 71", "Mâcon 71",
    "Thonon Evian GG FC", "US Feurs", "IS Selongey", "Olympique Lyonnais 2",
    "Bourgoin Jallieu FC",
))
_register_current_season_teams("regional 1", (
    "Stade Bordelais", "Stade Bordelais Football", "Stade Bordelais FC",
    "Bressuire", "FC Bressuire", "Football Club de Bressuire",
    "Pays de Saint-Omer", "Pays de Saint Omer",
    "US Pays de Saint-Omer", "US du Pays de Saint-Omer",
    "Union Sportive du Pays de Saint-Omer",
))
_register_current_season_teams("regional 2", (
    "Oberlauterbach", "US Oberlauterbach", "US Oberlauterbach-Eberbach",
    "US Oberlauterbach Eberbach", "Oberlauterbach-Eberbach",
))


def current_domestic_elo_league_for_team(
    team_name: Any,
    target_date: Any,
) -> Optional[str]:
    """Resolve current-season division from a dated official roster registry.

    This fallback is only active inside the 2026/27 season. It must not be used
    for historical backtests or future seasons without a refreshed roster list.
    """
    if not team_name or target_date is None:
        return None
    try:
        if isinstance(target_date, datetime):
            target_day = target_date.date()
        elif isinstance(target_date, date):
            target_day = target_date
        else:
            target_day = date.fromisoformat(str(target_date).strip()[:10])
    except (TypeError, ValueError):
        return None
    if not (_CURRENT_SEASON_START <= target_day <= _CURRENT_SEASON_END):
        return None
    exact = _CURRENT_SEASON_TEAM_LEAGUES.get(_normalise_label(team_name))
    if exact:
        return exact
    # Provider display names often add/remove leading club-type prefixes
    # (e.g. "CF Rayo Majadahonda" vs "Rayo Majadahonda"). Resolve these
    # aliases only when the normalized club core maps to exactly one division.
    core = _club_core_name(team_name)
    if not core:
        return None
    matching_leagues = {
        league for registered_name, league in _CURRENT_SEASON_TEAM_LEAGUES.items()
        if _club_core_name(registered_name) == core
    }
    return next(iter(matching_leagues)) if len(matching_leagues) == 1 else None


def espn_team_lookup_query_variants(league_slug: str) -> list[str]:
    """Return bounded ESPN /teams query variants for grouped competitions."""
    variants = ["limit=500"]
    for group in ESPN_TEAM_GROUP_PROBES.get(str(league_slug or "").strip(), ()):
        variants.append(f"limit=500&group={int(group)}")
    return variants


def _club_core_name(value: Any) -> str:
    """Normalize a club name while removing standard leading/trailing legal prefixes."""
    tokens = _normalise_label(value).split()
    while len(tokens) > 1 and tokens[0] in {"cf", "fc", "sc", "afc"}:
        tokens = tokens[1:]
    suffixes = (
        ("football", "club"),
        ("club", "de", "futbol"),
        ("futbol", "club"),
        ("afc",),
        ("fc",),
        ("cf",),
        ("sc",),
        ("club",),
    )
    changed = True
    while changed and len(tokens) > 1:
        changed = False
        for suffix in suffixes:
            if len(tokens) > len(suffix) and tuple(tokens[-len(suffix):]) == suffix:
                tokens = tokens[:-len(suffix)]
                changed = True
                break
    return " ".join(tokens)


def team_names_equivalent(expected_name: Any, observed_name: Any) -> bool:
    """Match only the same full club name or a standard trailing club suffix variant."""
    expected = _normalise_label(expected_name)
    observed = _normalise_label(observed_name)
    if not expected or not observed:
        return False
    if canonical_team_key(expected) == canonical_team_key(observed):
        return True
    return expected == observed or _club_core_name(expected) == _club_core_name(observed)


def find_matching_team_competitor(competitors: Any, team_name: str) -> Optional[dict]:
    """Find a club in an event by identity, never by a league-scoped numeric ID alone.

    ESPN team IDs are opaque and can be reused between competition namespaces.
    The /all schedule endpoint therefore needs a name check against each event's
    competitor before that result can be attributed to the requested club.
    Ambiguous/missing names fail closed.
    """
    if not isinstance(competitors, list):
        return None
    matches = []
    for competitor in competitors:
        if not isinstance(competitor, dict):
            continue
        team = competitor.get("team") or {}
        if not isinstance(team, dict):
            continue
        names = (team.get("displayName"), team.get("name"))
        if any(team_names_equivalent(team_name, value) for value in names if value):
            matches.append(competitor)
    return matches[0] if len(matches) == 1 else None


def resolve_espn_team_id_from_payload(payload: Any, team_name: str) -> str:
    """Resolve a team ID only when ESPN provides an unambiguous name match.

    A substring match is unsafe for clubs sharing generic words such as
    "Real", "United" or "City". In particular, location/nickname fields are
    fragments, not reliable identities. Accept exact display names and
    well-known trailing club suffix variants (for example "Real Avila CF").
    If more than one team fits, return no ID rather than borrowing another
    club's schedule and form.
    """
    target = _normalise_label(team_name)
    if not target:
        return ""

    candidates: Dict[str, Dict[str, Any]] = {}

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            team = node.get("team") if isinstance(node.get("team"), dict) else node
            if isinstance(team, dict):
                team_id = str(team.get("id") or "").strip()
                display = str(team.get("displayName") or team.get("name") or "").strip()
                if team_id and display:
                    entry = candidates.setdefault(team_id, {"display": display, "names": set()})
                    for value in (team.get("displayName"), team.get("name")):
                        normalized = _normalise_label(value)
                        if normalized:
                            entry["names"].add(normalized)
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(payload)
    if not candidates:
        return ""

    exact_ids = {
        team_id for team_id, candidate in candidates.items()
        if target in candidate["names"]
    }
    if len(exact_ids) == 1:
        return next(iter(exact_ids))
    if len(exact_ids) > 1:
        return ""

    target_core = _club_core_name(target)
    if not target_core:
        return ""
    suffix_ids = {
        team_id for team_id, candidate in candidates.items()
        if any(_club_core_name(name) == target_core for name in candidate["names"])
    }
    return next(iter(suffix_ids)) if len(suffix_ids) == 1 else ""


def related_recent_schedule_slugs(target_slug: str) -> list[str]:
    """Return the target competition, its domestic tiers, and major UEFA cups."""
    target = str(target_slug or "").strip()
    if not target or target == "db_fallback":
        return []
    country = target.split(".", 1)[0]
    if country == "uefa":
        # UEFA fixtures can involve clubs outside the traditional top-five
        # leagues. ESPN exposes Denmark's Superliga as den.1; include it so
        # Danish clubs do not collapse to continental-only or league-average
        # form. Keep this list explicit and bounded (never probe every league).
        domestic = (*MAJOR_DOMESTIC_TOP_FLIGHTS, "den.1")
    else:
        domestic = DOMESTIC_SCHEDULE_SLUGS.get(country, ())
    ordered = [target, *domestic, "uefa.champions", "uefa.europa"]
    return list(dict.fromkeys(x for x in ordered if x))


def elo_league_for_schedule_slug(slug: str) -> Optional[str]:
    return SCHEDULE_SLUG_TO_ELO_LEAGUE.get(str(slug or "").strip())


def competition_slug_from_label(
    label: Any,
    target_date: Any = None,
) -> Optional[str]:
    """Map known labels, preserving the 2026/27 French division renumbering.

    National 1/2 were renamed after Ligue 3 was created. Keep legacy mappings
    for historical seasons, and apply the new fourth-/fifth-tier labels only
    to fixtures dated inside the 2026/27 season.
    """
    key = _normalise_label(label)
    target_day = None
    try:
        if isinstance(target_date, datetime):
            target_day = target_date.date()
        elif isinstance(target_date, date):
            target_day = target_date
        elif target_date:
            target_day = date.fromisoformat(str(target_date).strip()[:10])
    except (TypeError, ValueError):
        target_day = None
    is_2026_27 = bool(
        target_day and date(2026, 7, 1) <= target_day <= date(2027, 6, 30)
    )

    has_national1_label = any(
        phrase in key for phrase in ("championnat national 1", "national 1", "national1")
    )
    has_national2_label = any(
        phrase in key for phrase in ("championnat national 2", "national 2", "national2")
    )
    if has_national1_label:
        return "fra.national1" if is_2026_27 else "fra.3"
    if has_national2_label:
        return "fra.national2_2026" if is_2026_27 else "fra.4"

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
            season.get("abbreviation"),
        ))
    elif isinstance(season, str):
        candidates.append(season)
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
        slug = competition_slug_from_label(label, target_date=event.get("date"))
        if slug:
            return slug, label
    return str(fallback_slug or ""), ""



def schedule_event_is_completed(event: Any, competition: Any = None) -> bool:
    """Return whether ESPN explicitly marks an event or its competition as final.

    ESPN can expose status on either the event or competition object. Recent
    form must not silently drop a finished result just because one level is
    absent or stale; any explicit completed/post marker is sufficient.
    """
    candidates = []
    if isinstance(event, dict):
        candidates.append(event.get("status"))
    if isinstance(competition, dict):
        candidates.append(competition.get("status"))
    elif isinstance(event, dict):
        competitions = event.get("competitions") or []
        if competitions and isinstance(competitions[0], dict):
            candidates.append(competitions[0].get("status"))

    for status in candidates:
        if not isinstance(status, dict):
            continue
        status_type = status.get("type")
        if not isinstance(status_type, dict):
            status_type = {}
        state = str(status_type.get("state") or status.get("state") or "").strip().lower()
        completed = status_type.get("completed")
        if state == "post" or completed is True:
            return True
        # Some ESPN variants provide a direct final flag without type.state.
        if status.get("completed") is True or str(status.get("name") or "").strip().upper() in {
            "STATUS_FINAL", "FINAL", "FT"
        }:
            return True
    return False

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
