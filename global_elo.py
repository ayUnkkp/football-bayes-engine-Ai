"""Conservative global club Elo prior for DFIS.

The ratings are rebuilt from verified historical match results. Domestic results
learn club strength inside each league; cross-league cup results also move a
small league-level offset. The resulting Elo gap is a prior for the existing
lambda pair, not a second 1X2 model or an additional online learner.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import deque
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Optional

from team_identity import canonical_team_name

def global_elo_cache_needs_refresh(
    now_utc: datetime,
    cache_at: Optional[datetime],
    dirty_at: Optional[datetime],
    retry_at: Optional[datetime],
    ttl: Any,
    debounce: Any,
) -> bool:
    """Return whether the process-local Elo cache should be rebuilt now.

    A fresh cache is retained while a recently-written finished match is
    inside the debounce window. The oldest-cache TTL remains a hard refresh
    boundary, except during the short retry backoff after a failed rebuild.
    """
    if retry_at is not None and now_utc < retry_at:
        return False
    if cache_at is None:
        return True
    if now_utc - cache_at >= ttl:
        return True
    if dirty_at is None:
        return False
    return now_utc - dirty_at >= debounce


ELO_VERSION = "DFIS-global-elo-v18-venue-aware-home-prior"

# Recent-form calibration reads the previous five completed fixtures per team.
# Keep eight to leave headroom for schedule-source differences without retaining
# every historical fixture-level Elo object in the 512 MiB Render process.
MATCH_SNAPSHOT_RETENTION_PER_TEAM = 8

# Euroranking club-Elo snapshot dated 2026-12-10. These are not DFIS-trained
# ratings: they are explicitly tagged, low-confidence priors until match
# history is ingested. Values are intentionally source-specific (not mixed
# with other providers' incompatible Elo scales).
EXTERNAL_ELO_REFERENCE_SEEDS = {
    "midtjylland": {
        "rating": 1598.0, "as_of": "2026-12-10T23:59:59+00:00",
        "reliability": 0.45, "source": "euroranking_2026-12-10",
    },
    "hajduk split": {
        "rating": 1488.0, "as_of": "2026-12-10T23:59:59+00:00",
        "reliability": 0.45, "source": "euroranking_2026-12-10",
    },
    "hnk hajduk split": {
        "rating": 1488.0, "as_of": "2026-12-10T23:59:59+00:00",
        "reliability": 0.45, "source": "euroranking_2026-12-10",
    },
}
DEFAULT_ELO = 1500.0
ELO_K = 12.0
HOME_ADVANTAGE_ELO = 45.0
LEAGUE_SHIFT_K = 1.5
MIN_TEAM_MATCHES = 8
ELO_LOG_GOAL_COEFFICIENT = 0.60
ELO_BASE_WEIGHT = 0.90
MAX_LOG_LAMBDA_SHIFT = 0.14
# Rolling-origin cross-league bridge fit: train through 2023-12-31,
# validate 2024-2025. These parameters estimate intrinsic club strength from
# bridge matches; same-division use is deliberately blended more conservatively.
# Spain-specific fit: 65 train / 53 test; MAE 1.755 -> 1.644 at blend 0.85.
# Global fit: 169 train / 110 test; MAE 1.936 -> 1.795 at blend 0.85.
CROSS_LEAGUE_ELO_GOAL_DIFF_PARAMS = {
    "esp": (0.0065700003, 0.0672620),
    "default": (0.0064691610, 0.3028558),
}
CROSS_LEAGUE_ELO_GOAL_DIFF_BLEND_BASE = 0.70
CROSS_LEAGUE_ELO_GOAL_DIFF_BLEND_MAX = 0.85
CROSS_LEAGUE_ELO_GOAL_DIFF_MAX_ABS = 2.60
CROSS_LEAGUE_LOCAL_OVERLAP_DISCOUNT = 0.35
# Same-division fixtures use a more conservative blend than validated cross-tier bridges.
SAME_LEAGUE_ELO_GOAL_DIFF_BLEND_BASE = 0.50
SAME_LEAGUE_ELO_GOAL_DIFF_BLEND_MAX = 0.70
LEAGUE_ASSIGNMENT_GRACE_DAYS = 180.0
LEAGUE_ASSIGNMENT_HALF_LIFE_DAYS = 180.0
MIN_LEAGUE_ASSIGNMENT_CONFIDENCE = 0.05
# Recent dated domestic records can identify a current tier without a manually
# maintained per-club roster. Older assignments decay and are ignored below
# this confidence; explicit current-season evidence remains fully trusted.
MIN_TIER_PROXY_CONFIDENCE = 0.30
# Approximate Elo-equivalent per domestic division when no cross-tier bridge exists.
# Direct cross-division results progressively replace this structural prior.
DOMESTIC_TIER_ELO_EQUIVALENT = 90.0
# A verified current-division mismatch is independent evidence, not a weak
# club rating. Its blend must therefore not collapse when either club has few
# individual matches. Direct results between the exact current tiers can raise
# the prior weight further; indirect league paths are never used here.
CURRENT_TIER_PRIOR_BLEND_BASE = 0.72
CURRENT_TIER_PRIOR_BLEND_MAX = 0.86
TIER_PRIOR_CONFLICT_EVIDENCE_COEFFICIENT = 1.10
DEFAULT_BASE_GOAL_DIFF_CONFIDENCE = 0.35


def normalize_team_key(value: Any) -> str:
    """Normalize a club name for matching; do not fuzzy-match unrelated clubs."""
    raw = unicodedata.normalize("NFKD", str(value or "").strip().casefold())
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", raw).strip()


def normalize_team_identity_key(value: Any) -> str:
    """Return a conservative club identity key with legal club suffixes removed.

    This is deliberately narrower than fuzzy matching: it removes only common
    legal-form tokens (FC/CF/SC/AFC/Club). Callers must reject ambiguous core
    matches, so two genuinely different clubs can never be merged by collision.
    """
    tokens = normalize_team_key(value).split()
    while len(tokens) > 1 and tokens[0] in {"cf", "fc", "sc", "afc"}:
        tokens.pop(0)
    suffixes = (
        ("football", "club"), ("club", "de", "futbol"),
        ("futbol", "club"), ("afc",), ("fc",), ("cf",), ("sc",), ("club",),
    )
    changed = True
    while changed and len(tokens) > 1:
        changed = False
        for suffix in suffixes:
            if len(tokens) > len(suffix) and tuple(tokens[-len(suffix):]) == suffix:
                del tokens[-len(suffix):]
                changed = True
                break
    return " ".join(tokens)


def _parse_datetime(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        current = value
    else:
        raw = str(value or "").strip()
        if not raw:
            return None
        try:
            current = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return None
    if current.tzinfo is None:
        return current.replace(tzinfo=timezone.utc)
    return current.astimezone(timezone.utc)


def historical_match_snapshot_key(kickoff_at: Any, home_team: Any, away_team: Any) -> str:
    """Stable day/team key for looking up each fixture's pre-kickoff Elo snapshot."""
    kickoff = _parse_datetime(kickoff_at)
    home_key = normalize_team_key(home_team)
    away_key = normalize_team_key(away_team)
    if kickoff is None or not home_key or not away_key:
        return ""
    return f"{kickoff.date().isoformat()}|{home_key}|{away_key}"


def _number(value: Any) -> Optional[float]:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _team_name(row: Dict[str, Any], side: str) -> str:
    value = row.get(f"{side}_team") or row.get(side)
    if isinstance(value, dict):
        value = value.get("canonical_name") or value.get("name")
    return str(value or "").strip()


def _competition_name(row: Dict[str, Any]) -> str:
    value = row.get("league") or row.get("competition") or ""
    if isinstance(value, dict):
        value = value.get("canonical_name") or value.get("name") or ""
    return str(value or "").strip()


def _competition_type(row: Dict[str, Any]) -> str:
    raw = str(row.get("competition_type") or "").strip().casefold()
    if raw in {"league", "domestic_league"}:
        return "league"
    if raw in {"cup", "euro", "international"}:
        return "cup"
    name = _competition_name(row).casefold()
    if "champions" in name or "europa" in name or "conference league" in name:
        return "cup"
    # Provider competition_type can be blank. Recognize common domestic
    # competition labels before falling back to the conservative cup default;
    # labels such as "La Liga", "Serie A" and "Bundesliga" do not contain the
    # English word "league" but are domestic leagues.
    domestic_markers = (
        "la liga", "liga", "division", "división", "federacion", "federación",
        "serie a", "serie b", "serie c", "serie d", "bundesliga",
        "ligue 1", "ligue 2", "premier league", "championship",
        "league one", "league two", "national league", "regionalliga",
        "oberliga", "eccellenza", "eredivisie", "primeira liga",
        "primeira divisao", "primeira divisão", "super league",
    )
    if any(marker in name for marker in domestic_markers):
        return "league"
    return "league" if "league" in name else "cup"


def _league_key(value: str) -> str:
    key = normalize_team_key(value)
    # Competition feeds often append a regional/group suffix to the same
    # national division (e.g. "Segunda Federacion Group 3"). Remove only
    # explicit group labels; do not collapse genuinely different divisions.
    key = re.sub(
        r"\s+(?:group|grupo|gruppo|groupe|girone)\s+(?:[a-z]+|[0-9]+)(?:\s+.*)?$",
        "",
        key,
    ).strip()
    aliases = {
        "english premier league": "premier league",
        "england premier league": "premier league",
        "spanish la liga": "la liga",
        "italian serie a": "serie a",
        "german bundesliga": "bundesliga",
        "french ligue 1": "ligue 1",
        "primera rfef": "primera federacion",
        "primera division rfef": "primera federacion",
        "segunda rfef": "segunda federacion",
        "segunda division rfef": "segunda federacion",
        "tercera rfef": "tercera federacion",
        "tercera division rfef": "tercera federacion",
        "championnat national 2": "national 2",
        "championnat national 3": "national 3",
        "championnat national": "national",
    }
    return aliases.get(key, key)


def _league_pair_key(first: str, second: str) -> str:
    """Canonical key for direct evidence linking two competition levels."""
    left, right = sorted((_league_key(first), _league_key(second)))
    return f"{left}|{right}"


# Domestic pyramid levels (1 = top flight). These are used only when both
# clubs have a fresh current domestic assignment; old historical labels alone
# are never enough to activate the hierarchy fallback.
_DOMESTIC_LEAGUE_TIERS = {
    # Spain: Primera Division through the RFEF pyramid.
    "la liga": ("esp", 1),
    "segunda division": ("esp", 2),
    "primera federacion": ("esp", 3),
    "segunda federacion": ("esp", 4),
    "tercera federacion": ("esp", 5),
    # England: include the National League regional divisions.
    "premier league": ("eng", 1),
    "championship": ("eng", 2),
    "league one": ("eng", 3),
    "league two": ("eng", 4),
    "national league": ("eng", 5),
    "national league north": ("eng", 6),
    "national league south": ("eng", 6),
    # Italy.
    "serie a": ("ita", 1),
    "serie b": ("ita", 2),
    "serie c": ("ita", 3),
    "serie d": ("ita", 4),
    "eccellenza": ("ita", 5),
    # Germany.
    "bundesliga": ("ger", 1),
    "2 bundesliga": ("ger", 2),
    "3 liga": ("ger", 3),
    "regionalliga": ("ger", 4),
    "oberliga": ("ger", 5),
    # France.
    "ligue 1": ("fra", 1),
    "ligue 2": ("fra", 2),
    "national": ("fra", 3),
    "national 1": ("fra", 4),
    "national 2": ("fra", 4),  # legacy fourth-tier label before the 2026/27 rename
    "national 2 2026 27": ("fra", 5),
    "national 3": ("fra", 5),
    "regional 1": ("fra", 6),
    "regional 2": ("fra", 7),
    # Additional European pyramids surfaced by ESPN's all-team schedule.
    "eredivisie": ("ned", 1),
    "eerste divisie": ("ned", 2),
    "tweede divisie": ("ned", 3),
    "derde divisie": ("ned", 4),
    "primeira liga": ("por", 1),
    "liga portugal 2": ("por", 2),
    "liga 3": ("por", 3),
    "campeonato de portugal": ("por", 4),
    "scottish premiership": ("sco", 1),
    "scottish championship": ("sco", 2),
    "scottish league one": ("sco", 3),
    "scottish league two": ("sco", 4),
    "pro league": ("bel", 1),
    "challenger pro league": ("bel", 2),
    "belgian national division 1": ("bel", 3),
    "super lig": ("tur", 1),
    "tff 1 lig": ("tur", 2),
    "tff 2 lig": ("tur", 3),
    "tff 3 lig": ("tur", 4),
}


def _league_tier_info(value: str) -> Optional[tuple[str, int]]:
    key = _league_key(str(value or ""))
    exact = _DOMESTIC_LEAGUE_TIERS.get(key)
    if exact:
        return exact
    # Regional names are sometimes supplied as "Regionalliga West" or
    # "Oberliga Bayern"; they remain within one national tier.
    if key.startswith("regionalliga "):
        return ("ger", 4)
    if key.startswith("oberliga "):
        return ("ger", 5)
    if key.startswith("eccellenza "):
        return ("ita", 5)
    return None


def _same_country_tier_pair(first: str, second: str) -> bool:
    left, right = _league_tier_info(first), _league_tier_info(second)
    return bool(left and right and left[0] == right[0])


def _goal_margin_multiplier(goal_difference: int) -> float:
    if goal_difference <= 1:
        return 1.0
    return min(2.5, 1.0 + math.log(float(goal_difference)))




def _widest_league_bridge_support(
    first: str,
    second: str,
    pair_counts: Optional[Dict[str, Any]],
) -> int:
    """Return strongest bottleneck support across any league-bridge path."""
    left, right = _league_key(first), _league_key(second)
    if not left or not right:
        return 0
    if left == right:
        return 10**9
    graph: Dict[str, Dict[str, int]] = {}
    for pair_key, raw_count in (pair_counts or {}).items():
        try:
            count = max(0, int(raw_count or 0))
        except (TypeError, ValueError):
            count = 0
        if count <= 0 or "|" not in str(pair_key):
            continue
        a, b = str(pair_key).split("|", 1)
        if not a or not b:
            continue
        graph.setdefault(a, {})[b] = max(graph.get(a, {}).get(b, 0), count)
        graph.setdefault(b, {})[a] = max(graph.get(b, {}).get(a, 0), count)
    best = {left: 10**9}
    pending = {left}
    while pending:
        current = max(pending, key=lambda node: best.get(node, 0))
        pending.remove(current)
        current_support = best[current]
        if current == right:
            return 0 if current_support == 10**9 else current_support
        for neighbor, edge_support in graph.get(current, {}).items():
            candidate = min(current_support, edge_support)
            if candidate > best.get(neighbor, 0):
                best[neighbor] = candidate
                pending.add(neighbor)
    return 0


def _build_league_bridge_support(
    pair_counts: Optional[Dict[str, Any]],
) -> Dict[str, int]:
    """Precompute indirect league connectivity for every observed league pair."""
    leagues = set()
    for pair_key in (pair_counts or {}):
        if "|" in str(pair_key):
            leagues.update(str(pair_key).split("|", 1))
    output: Dict[str, int] = {}
    ordered = sorted(leagues)
    for index, first in enumerate(ordered):
        for second in ordered[index + 1:]:
            support = _widest_league_bridge_support(first, second, pair_counts)
            if support > 0:
                output[_league_pair_key(first, second)] = support
    return output


def _build_team_match_network(
    neighbors: Dict[str, set[str]],
) -> Dict[str, Dict[str, Any]]:
    """Build connected components of the historical team-vs-team result graph."""
    remaining = set(neighbors)
    output: Dict[str, Dict[str, Any]] = {}
    while remaining:
        root = min(remaining)
        stack = [root]
        component = set()
        while stack:
            current = stack.pop()
            if current in component:
                continue
            component.add(current)
            stack.extend(neighbors.get(current, set()) - component)
        remaining.difference_update(component)
        component_id = min(component)
        for team_key in component:
            output[team_key] = {
                "component_id": component_id,
                "component_size": len(component),
            }
    return output


def build_global_elo_ratings(
    match_rows: Iterable[Dict[str, Any]],
    aliases: Optional[Dict[str, str]] = None,
    registered_teams: Optional[Iterable[Any]] = None,
) -> Dict[str, Any]:
    """Replay historical results chronologically into one conservative Elo scale.

    Resolve provider/competition name variants before creating Elo keys so one
    real club cannot accumulate separate ratings under alternate spellings.
    """
    ordered = []
    for row in match_rows or []:
        if not isinstance(row, dict):
            continue
        kickoff = _parse_datetime(row.get("kickoff_at") or row.get("match_date"))
        home = canonical_team_name(_team_name(row, "home"), aliases)
        away = canonical_team_name(_team_name(row, "away"), aliases)
        home_score = _number(row.get("home_score") if row.get("home_score") is not None else row.get("hg"))
        away_score = _number(row.get("away_score") if row.get("away_score") is not None else row.get("ag"))
        if (
            kickoff is None
            or not home
            or not away
            or normalize_team_key(home) == normalize_team_key(away)
            or home_score is None
            or away_score is None
            or home_score < 0
            or away_score < 0
        ):
            continue
        # Keep a reference to the source row instead of allocating another
        # per-match dictionary. The replay below only reads these rows.
        ordered.append((
            kickoff,
            normalize_team_key(home),
            normalize_team_key(away),
            row,
        ))

    ordered.sort(key=lambda item: (item[0], item[1], item[2]))
    ratings: Dict[str, float] = {}
    names: Dict[str, str] = {}
    matches_played: Dict[str, int] = {}
    # Register every known club before replaying results. Clubs with no
    # completed result yet receive a neutral prior and can accumulate Elo as
    # soon as their first verified final score enters the history feed.
    registered_seed_count = 0
    for registered in registered_teams or []:
        raw_name = (
            registered.get("canonical_name") or registered.get("name")
            if isinstance(registered, dict) else registered
        )
        team_name = canonical_team_name(raw_name, aliases)
        team_key = normalize_team_key(team_name)
        if not team_key:
            continue
        if team_key not in ratings:
            ratings[team_key] = DEFAULT_ELO
            names[team_key] = team_name
            matches_played[team_key] = 0
            registered_seed_count += 1
    cross_league_played: Dict[str, int] = {}
    team_league: Dict[str, str] = {}
    team_season: Dict[str, str] = {}
    league_offsets: Dict[str, float] = {}
    league_cross_games: Dict[str, int] = {}
    league_pair_cross_games: Dict[str, int] = {}
    team_neighbors: Dict[str, set[str]] = {}
    last_match_at: Dict[str, datetime] = {}
    league_last_match_at: Dict[str, datetime] = {}
    cross_league_match_count = 0
    # Compact fixture-level pre-kickoff ratings let recent-form evaluation
    # judge opponents as they were at that historical match, not as they are today.
    match_snapshots: Dict[str, Dict[str, Any]] = {}
    recent_snapshot_keys_by_team: Dict[str, deque[str]] = {}
    match_snapshot_ref_counts: Dict[str, int] = {}

    for kickoff, home_key, away_key, source_row in ordered:
        # Derive the small set of fields needed for this replay step from the
        # original row. This avoids holding a second dictionary for every match.
        home_name = canonical_team_name(_team_name(source_row, "home"), aliases)
        away_name = canonical_team_name(_team_name(source_row, "away"), aliases)
        home_score_raw = _number(
            source_row.get("home_score") if source_row.get("home_score") is not None
            else source_row.get("hg")
        )
        away_score_raw = _number(
            source_row.get("away_score") if source_row.get("away_score") is not None
            else source_row.get("ag")
        )
        home_score = int(round(home_score_raw))
        away_score = int(round(away_score_raw))
        competition = _competition_name(source_row)
        competition_type = _competition_type(source_row)
        league_key = _league_key(competition) if competition_type == "league" else ""
        season = str(source_row.get("season") or "").strip()

        team_neighbors.setdefault(home_key, set()).add(away_key)
        team_neighbors.setdefault(away_key, set()).add(home_key)
        home_league = league_key if competition_type == "league" else team_league.get(home_key, "")
        away_league = league_key if competition_type == "league" else team_league.get(away_key, "")

        # A returning club is gently pulled toward its division mean at a new
        # season. This prevents a three-year-old rating from dominating forever.
        for team_key, team_name, league_key in (
            (home_key, home_name, home_league),
            (away_key, away_name, away_league),
        ):
            names[team_key] = team_name
            ratings.setdefault(team_key, DEFAULT_ELO)
            if competition_type == "league" and league_key:
                previous_season = team_season.get(team_key)
                previous_league = team_league.get(team_key)
                if season and previous_season and season != previous_season and previous_league == league_key:
                    peer_ratings = [
                        rating for other, rating in ratings.items()
                        if other != team_key and team_league.get(other) == league_key
                    ]
                    if peer_ratings:
                        division_mean = sum(peer_ratings) / len(peer_ratings)
                        ratings[team_key] = division_mean + 0.88 * (ratings[team_key] - division_mean)
                team_league[team_key] = league_key
                if season:
                    team_season[team_key] = season

        home_league = team_league.get(home_key, home_league)
        away_league = team_league.get(away_key, away_league)
        cross_league = bool(
            competition_type != "league"
            and home_league
            and away_league
            and home_league != away_league
        )

        home_rating = ratings[home_key] + league_offsets.get(home_league, 0.0)
        away_rating = ratings[away_key] + league_offsets.get(away_league, 0.0)
        snapshot_key = historical_match_snapshot_key(kickoff, home_key, away_key)
        if snapshot_key:
            match_snapshots[snapshot_key] = {
                "kickoff_at": kickoff.isoformat(),
                "match_id": str(source_row.get("match_id") or source_row.get("source_key") or ""),
                "home": {
                    "rating": round(home_rating, 2),
                    "matches": matches_played.get(home_key, 0),
                    "last_match_at": last_match_at[home_key].isoformat() if home_key in last_match_at else None,
                },
                "away": {
                    "rating": round(away_rating, 2),
                    "matches": matches_played.get(away_key, 0),
                    "last_match_at": last_match_at[away_key].isoformat() if away_key in last_match_at else None,
                },
                "home_score": home_score,
                "away_score": away_score,
            }
            for team_key in (home_key, away_key):
                team_snapshot_keys = recent_snapshot_keys_by_team.setdefault(
                    team_key, deque()
                )
                team_snapshot_keys.append(snapshot_key)
                match_snapshot_ref_counts[snapshot_key] = (
                    match_snapshot_ref_counts.get(snapshot_key, 0) + 1
                )
                while len(team_snapshot_keys) > MATCH_SNAPSHOT_RETENTION_PER_TEAM:
                    expired_key = team_snapshot_keys.popleft()
                    remaining_refs = match_snapshot_ref_counts.get(expired_key, 0) - 1
                    if remaining_refs <= 0:
                        match_snapshot_ref_counts.pop(expired_key, None)
                        match_snapshots.pop(expired_key, None)
                    else:
                        match_snapshot_ref_counts[expired_key] = remaining_refs
        expected_home = 1.0 / (
            1.0 + math.pow(10.0, -((home_rating - away_rating + HOME_ADVANTAGE_ELO) / 400.0))
        )
        if home_score > away_score:
            actual_home = 1.0
        elif home_score < away_score:
            actual_home = 0.0
        else:
            actual_home = 0.5

        residual = actual_home - expected_home
        margin = _goal_margin_multiplier(abs(home_score - away_score))
        # Faster adaptation for clubs with little history; mature clubs use K=12.
        sample_before = min(matches_played.get(home_key, 0), matches_played.get(away_key, 0))
        k_factor = 16.0 if sample_before < 8 else ELO_K
        delta = k_factor * margin * residual
        ratings[home_key] += delta
        ratings[away_key] -= delta

        if cross_league:
            league_shift = LEAGUE_SHIFT_K * residual
            league_offsets[home_league] = league_offsets.get(home_league, 0.0) + league_shift
            league_offsets[away_league] = league_offsets.get(away_league, 0.0) - league_shift
            league_cross_games[home_league] = league_cross_games.get(home_league, 0) + 1
            league_cross_games[away_league] = league_cross_games.get(away_league, 0) + 1
            pair_key = _league_pair_key(home_league, away_league)
            league_pair_cross_games[pair_key] = league_pair_cross_games.get(pair_key, 0) + 1
            cross_league_played[home_key] = cross_league_played.get(home_key, 0) + 1
            cross_league_played[away_key] = cross_league_played.get(away_key, 0) + 1
            cross_league_match_count += 1

        matches_played[home_key] = matches_played.get(home_key, 0) + 1
        matches_played[away_key] = matches_played.get(away_key, 0) + 1
        last_match_at[home_key] = kickoff
        last_match_at[away_key] = kickoff
        if competition_type == "league":
            if home_league:
                league_last_match_at[home_key] = kickoff
            if away_league:
                league_last_match_at[away_key] = kickoff

    teams = {}
    for team_key, rating in ratings.items():
        league_key = team_league.get(team_key, "")
        teams[team_key] = {
            "name": names.get(team_key, team_key),
            "rating": round(rating + league_offsets.get(league_key, 0.0), 2),
            "team_rating": round(rating, 2),
            "league": league_key,
            "matches": matches_played.get(team_key, 0),
            "cross_league_matches": cross_league_played.get(team_key, 0),
            "last_match_at": last_match_at[team_key].isoformat() if team_key in last_match_at else None,
            "league_last_match_at": league_last_match_at[team_key].isoformat() if team_key in league_last_match_at else None,
        }

    return {
        "version": ELO_VERSION,
        "matches_used": len(ordered),
        "rated_teams": len(teams),
        "teams_with_match_history": sum(1 for count in matches_played.values() if count > 0),
        "registered_teams_seeded": registered_seed_count,
        "cross_league_matches": cross_league_match_count,
        "teams": teams,
        "match_snapshots": match_snapshots,
        "team_network": _build_team_match_network(team_neighbors),
        "league_offsets": {key: round(value, 3) for key, value in league_offsets.items()},
        "league_cross_games": league_cross_games,
        "league_pair_cross_games": league_pair_cross_games,
        "league_bridge_support": _build_league_bridge_support(league_pair_cross_games),
    }


def merge_external_elo_results(
    match_rows: Iterable[Dict[str, Any]],
    external_rows: Iterable[Dict[str, Any]],
    aliases: Optional[Dict[str, str]] = None,
    canonical_names: Optional[Iterable[str]] = None,
    as_of: Any = None,
) -> tuple[list[Dict[str, Any]], Dict[str, int]]:
    """Merge license-cleared, date-only historical results into the Elo input.

    External match dates do not include kickoff times. They are placed at the
    end of their UTC calendar day so a historical prediction on that same day
    can never accidentally consume a result that may have happened later.
    Same-day and future external rows are excluded until the next UTC day.
    Duplicate fixtures already present in the canonical match table are skipped.
    """
    # Existing rows are read-only in this function. Keep references rather
    # than cloning every dictionary; only genuinely new external rows are allocated.
    combined = [row for row in (match_rows or []) if isinstance(row, dict)]
    alias_map = {
        normalize_team_key(key): normalize_team_key(value)
        for key, value in (aliases or {}).items()
        if normalize_team_key(key) and normalize_team_key(value)
    }
    canonical_by_key = {
        normalize_team_key(name): str(name).strip()
        for name in (canonical_names or [])
        if str(name or "").strip()
    }

    def canonical_name(value: Any) -> str:
        raw = str(value or "").strip()
        key = normalize_team_key(raw)
        canonical_key = alias_map.get(key, key)
        return canonical_by_key.get(canonical_key, raw)

    def signature(row: Dict[str, Any]) -> Optional[tuple[Any, ...]]:
        kickoff = _parse_datetime(row.get("kickoff_at") or row.get("match_date"))
        home = _team_name(row, "home")
        away = _team_name(row, "away")
        home_score = _number(row.get("home_score") if row.get("home_score") is not None else row.get("hg"))
        away_score = _number(row.get("away_score") if row.get("away_score") is not None else row.get("ag"))
        if kickoff is None or not home or not away or home_score is None or away_score is None:
            return None
        return (
            kickoff.date().isoformat(),
            normalize_team_key(canonical_name(home)),
            normalize_team_key(canonical_name(away)),
            int(round(home_score)),
            int(round(away_score)),
        )

    seen = {key for row in combined if (key := signature(row)) is not None}
    now = _parse_datetime(as_of) or datetime.now(timezone.utc)
    stats = {
        "external_rows_seen": 0,
        "external_rows_added": 0,
        "external_rows_duplicate": 0,
        "external_rows_same_day_or_future": 0,
        "external_rows_invalid": 0,
    }

    for source_row in external_rows or []:
        if not isinstance(source_row, dict):
            stats["external_rows_invalid"] += 1
            continue
        stats["external_rows_seen"] += 1
        kickoff = _parse_datetime(source_row.get("kickoff_at") or source_row.get("match_date"))
        home = canonical_name(source_row.get("home_team") or source_row.get("home"))
        away = canonical_name(source_row.get("away_team") or source_row.get("away"))
        home_score = _number(source_row.get("home_score") if source_row.get("home_score") is not None else source_row.get("hg"))
        away_score = _number(source_row.get("away_score") if source_row.get("away_score") is not None else source_row.get("ag"))
        if (
            kickoff is None
            or not home
            or not away
            or normalize_team_key(home) == normalize_team_key(away)
            or home_score is None
            or away_score is None
            or home_score < 0
            or away_score < 0
        ):
            stats["external_rows_invalid"] += 1
            continue
        # The source provides dates, not kick-off times. Excluding today's rows
        # avoids look-ahead leakage for fixtures later on the same UTC date.
        if kickoff.date() >= now.date():
            stats["external_rows_same_day_or_future"] += 1
            continue
        day_end = datetime(
            kickoff.year, kickoff.month, kickoff.day,
            23, 59, 59, tzinfo=timezone.utc,
        )
        row = {
            "kickoff_at": day_end.isoformat(),
            "home_team": home,
            "away_team": away,
            "home_score": int(round(home_score)),
            "away_score": int(round(away_score)),
            "league": str(source_row.get("competition") or source_row.get("league") or ""),
            "competition_type": str(source_row.get("competition_type") or "league"),
            "season": str(source_row.get("season") or ""),
        }
        key = signature(row)
        if key is None:
            stats["external_rows_invalid"] += 1
            continue
        if key in seen:
            stats["external_rows_duplicate"] += 1
            continue
        seen.add(key)
        combined.append(row)
        stats["external_rows_added"] += 1

    return combined, stats


def normalize_history_elo_results(
    history_rows: Iterable[Dict[str, Any]],
) -> list[Dict[str, Any]]:
    """Normalize completed DFIS history rows for the isolated Elo rebuild.

    matches_history is the live historical-results feed. It can contain a newer
    final score while the normalized matches table is still awaiting sync. Only
    completed, scored rows are accepted; the normal merge helper then performs
    canonical-name matching, duplicate removal and same-day/future protection.
    """
    normalized: list[Dict[str, Any]] = []
    cup_markers = (
        "cup", "copa", "coppa", "pokal", "champions league",
        "europa league", "conference league", "super cup", "supercopa",
    )
    for source_row in history_rows or []:
        if not isinstance(source_row, dict):
            continue
        status = str(source_row.get("status") or "").strip().upper()
        if status not in {"FINISHED", "FT", "COMPLETED"}:
            continue

        match_dt = _parse_datetime(
            source_row.get("match_date") or source_row.get("kickoff_at")
        )
        home = str(source_row.get("home_team") or "").strip()
        away = str(source_row.get("away_team") or "").strip()
        home_score = _number(source_row.get("home_score"))
        away_score = _number(source_row.get("away_score"))
        if (
            match_dt is None
            or not home
            or not away
            or normalize_team_key(home) == normalize_team_key(away)
            or home_score is None
            or away_score is None
            or home_score < 0
            or away_score < 0
            or home_score > 20
            or away_score > 20
        ):
            continue

        competition = str(
            source_row.get("league") or source_row.get("competition") or ""
        ).strip()
        explicit_type = str(source_row.get("competition_type") or "").strip().lower()
        if explicit_type in {"league", "cup"}:
            competition_type = explicit_type
        else:
            label = competition.casefold()
            competition_type = (
                "cup"
                if any(marker in label for marker in cup_markers)
                or any(marker in competition for marker in ("杯", "欧冠", "欧联", "欧协联"))
                else "league"
            )

        utc_dt = match_dt.astimezone(timezone.utc)
        season_start = utc_dt.year if utc_dt.month >= 7 else utc_dt.year - 1
        season = str(
            source_row.get("season")
            or f"{season_start}-{(season_start + 1) % 100:02d}"
        )
        normalized.append({
            "match_date": utc_dt.isoformat(),
            "home_team": home,
            "away_team": away,
            "home_score": int(round(home_score)),
            "away_score": int(round(away_score)),
            "competition": competition or "Unknown competition",
            "competition_type": competition_type,
            "season": season,
        })
    return normalized


def build_team_record_lookup(
    records: Optional[Dict[str, Any]],
    aliases: Optional[Dict[str, str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Build an exact normalized lookup for team records and known aliases.

    Internal metadata keys (prefixed with '_') are excluded. This prevents a
    provider spelling variant from silently losing opponent-strength evidence
    and falling back to a neutral rating.
    """
    lookup: Dict[str, Dict[str, Any]] = {}
    for name, record in (records or {}).items():
        if str(name).startswith("_") or not isinstance(record, dict):
            continue
        key = normalize_team_key(name)
        if key:
            lookup[key] = record

    for alias, canonical in (aliases or {}).items():
        alias_key = normalize_team_key(alias)
        canonical_key = normalize_team_key(canonical)
        if alias_key and canonical_key and canonical_key in lookup:
            lookup[alias_key] = lookup[canonical_key]
    return lookup


def _local_rating_reliability(local_record: Any) -> float:
    if not isinstance(local_record, dict):
        return 0.0
    try:
        count = max(0, int(local_record.get("matches_learned") or 0))
    except (TypeError, ValueError):
        count = 0
    return count / (count + 5.0) if count else 0.0


def _team_age_reliability(record: Dict[str, Any], target_date: Any) -> float:
    explicit = _number(record.get("rating_reliability_override"))
    if explicit is not None:
        return max(0.0, min(1.0, explicit))
    try:
        matches = max(0, int(record.get("matches") or 0))
    except (TypeError, ValueError):
        matches = 0
    sample_reliability = matches / (matches + 12.0) if matches else 0.0
    last_match = _parse_datetime(record.get("last_match_at"))
    target = _parse_datetime(target_date) or datetime.now(timezone.utc)
    if last_match is None:
        return 0.0
    age_days = max(0.0, (target - last_match).total_seconds() / 86400.0)
    freshness = math.exp(-age_days / 900.0)
    return sample_reliability * freshness



def team_strength_factor_from_elo(
    record: Optional[Dict[str, Any]],
    target_date: Any = None,
) -> tuple[float, float]:
    """Return a reliability-shrunk overall club-strength factor from Elo.

    The factor is centered at 1.0, bounded, and unavailable when the record has
    no dated pre-target evidence. It is intended as a fallback for opponent-
    aware recent-form conditioning when local attack/defence ratings are absent.
    """
    if not isinstance(record, dict):
        return 1.0, 0.0
    rating = _number(record.get("rating"))
    if rating is None:
        return 1.0, 0.0
    try:
        matches = max(0, int(record.get("matches") or 0))
    except (TypeError, ValueError):
        matches = 0
    last_match = _parse_datetime(record.get("last_match_at"))
    target = _parse_datetime(target_date) or datetime.now(timezone.utc)
    if matches <= 0 or last_match is None or last_match >= target:
        return 1.0, 0.0

    age_days = max(0.0, (target - last_match).total_seconds() / 86400.0)
    freshness = math.exp(-age_days / 900.0)
    reliability = (matches / (matches + 16.0)) * freshness
    raw_factor = math.exp((rating - DEFAULT_ELO) / 700.0)
    raw_factor = max(0.70, min(1.45, raw_factor))
    effective = 1.0 + reliability * (raw_factor - 1.0)
    return round(max(0.75, min(1.35, effective)), 4), round(reliability, 4)


def apply_global_elo_lambda_adjustment(
    lambda_home: float,
    lambda_away: float,
    home_team: str,
    away_team: str,
    elo_data: Optional[Dict[str, Any]] = None,
    local_ratings: Optional[Dict[str, Any]] = None,
    target_date: Any = None,
    current_league_overrides: Optional[Dict[str, str]] = None,
    base_goal_diff_confidence: Optional[float] = None,
    home_advantage_goal_diff: Optional[float] = None,
) -> Dict[str, Any]:
    """Apply a competition-independent club-strength prior to expected goals.

    Historical cross-league bridge results calibrate the relationship between
    club Elo difference and goal difference. The resulting club-strength prior
    applies to every target competition; cup/league context remains in the
    separate pre-match context layer. Current-division data is used for safe
    Elo rebasing, not as a switch that decides whether club strength matters.
    """
    home_lambda = max(0.0, float(lambda_home))
    away_lambda = max(0.0, float(lambda_away))
    base_total = home_lambda + away_lambda
    try:
        base_goal_diff_confidence_value = (
            DEFAULT_BASE_GOAL_DIFF_CONFIDENCE
            if base_goal_diff_confidence is None
            else max(0.0, min(1.0, float(base_goal_diff_confidence)))
        )
        if not math.isfinite(base_goal_diff_confidence_value):
            base_goal_diff_confidence_value = DEFAULT_BASE_GOAL_DIFF_CONFIDENCE
    except (TypeError, ValueError):
        base_goal_diff_confidence_value = DEFAULT_BASE_GOAL_DIFF_CONFIDENCE

    def unchanged(reason: str, **extra: Any) -> Dict[str, Any]:
        diagnostics = {
            "version": ELO_VERSION,
            "applied": False,
            "reason": reason,
            "elo_gap": None,
            "lambda_log_shift": 0.0,
        }
        diagnostics.update(extra)
        return {
            "lambda_home": home_lambda,
            "lambda_away": away_lambda,
            "diagnostics": diagnostics,
        }

    # Global Elo is an optional historical prior, not a prerequisite for
    # using the independently learned DFIS team ratings. During cold starts,
    # cache rebuild failures or incomplete provider histories, keep the local
    # attack/defence fallback active instead of silently reverting to league
    # home/away averages. An empty global map remains a valid empty prior.
    data = elo_data if isinstance(elo_data, dict) else {}
    teams = data.get("teams")
    if not isinstance(teams, dict):
        teams = {}
    if base_total <= 0.0:
        return unchanged("unavailable")

    aliases = data.get("aliases") or {}
    home_key = normalize_team_key(home_team)
    away_key = normalize_team_key(away_team)
    current_overrides = {
        normalize_team_key(team): _league_key(str(league))
        for team, league in (current_league_overrides or {}).items()
        if normalize_team_key(team) and str(league or "").strip()
    }
    for alias, canonical in aliases.items():
        alias_key = normalize_team_key(alias)
        canonical_key = normalize_team_key(canonical)
        if alias_key and canonical_key and canonical_key in current_overrides:
            current_overrides.setdefault(alias_key, current_overrides[canonical_key])

    def unique_core_value(mapping: Dict[str, Any], name: str) -> Any:
        core = normalize_team_identity_key(name)
        if not core:
            return None
        matches = [
            value for key, value in mapping.items()
            if normalize_team_identity_key(key) == core
        ]
        return matches[0] if len(matches) == 1 else None

    # Build suffix-insensitive views only for unambiguous club identities.
    # Exact canonical/alias matches always take precedence.
    core_team_lookup: Dict[str, Any] = {}
    core_groups: Dict[str, list[Any]] = {}
    for key, value in teams.items():
        core = normalize_team_identity_key(key)
        if core:
            core_groups.setdefault(core, []).append(value)
    core_team_lookup = {
        key: values[0] for key, values in core_groups.items() if len(values) == 1
    }
    core_override_groups: Dict[str, list[str]] = {}
    for key, value in current_overrides.items():
        core = normalize_team_identity_key(key)
        if core:
            core_override_groups.setdefault(core, []).append(value)
    core_current_overrides = {
        key: values[0] for key, values in core_override_groups.items()
        if len(set(values)) == 1
    }

    def current_override_for(team_name: str) -> str:
        exact_key = normalize_team_key(team_name)
        return (
            current_overrides.get(exact_key)
            or core_current_overrides.get(normalize_team_identity_key(team_name))
            or ""
        )

    local_lookup = build_team_record_lookup(local_ratings, aliases=aliases)
    core_local_groups: Dict[str, list[Any]] = {}
    for key, value in local_lookup.items():
        core = normalize_team_identity_key(key)
        if core:
            core_local_groups.setdefault(core, []).append(value)
    core_local_lookup = {
        key: values[0] for key, values in core_local_groups.items()
        if len(values) == 1
    }
    team_network = data.get("team_network") or {}
    home_network = team_network.get(home_key) or team_network.get(
        normalize_team_key(aliases.get(home_key) or "")
    ) or team_network.get(normalize_team_identity_key(home_team)) or {}
    away_network = team_network.get(away_key) or team_network.get(
        normalize_team_key(aliases.get(away_key) or "")
    ) or team_network.get(normalize_team_identity_key(away_team)) or {}
    network_connected = bool(
        home_network.get("component_id")
        and home_network.get("component_id") == away_network.get("component_id")
    )

    def local_proxy_record(team_key: str, display_name: str) -> Optional[Dict[str, Any]]:
        display_core = normalize_team_identity_key(display_name)
        local = local_lookup.get(team_key) or core_local_lookup.get(display_core) or {}
        if not isinstance(local, dict):
            return None
        try:
            matches = max(0, int(local.get("matches_learned") or 0))
        except (TypeError, ValueError):
            matches = 0
        attack = _number(local.get("attack_strength"))
        defence_weakness = _number(local.get("defense_weakness"))
        if matches <= 0 or attack is None or defence_weakness is None:
            return None
        factor = math.sqrt(
            max(0.60, min(1.60, attack))
            / max(0.60, min(1.60, defence_weakness))
        )
        factor = max(0.70, min(1.35, factor))
        rating = DEFAULT_ELO + 400.0 * math.log10(factor)
        updated_at = local.get("updated_at")
        league = _league_key(str(local.get("league") or ""))
        return {
            "name": display_name,
            "rating": rating,
            "team_rating": rating - (_number((data.get("league_offsets") or {}).get(league)) or 0.0) if league else rating,
            "league": league,
            "matches": matches,
            "last_match_at": updated_at,
            "league_last_match_at": updated_at if league else None,
        }

    def resolve_record(team_key: str, display_name: str) -> tuple[Optional[Dict[str, Any]], str]:
        canonical_key = normalize_team_key(aliases.get(team_key) or "")
        display_core = normalize_team_identity_key(display_name)
        record = (
            teams.get(team_key)
            or (teams.get(canonical_key) if canonical_key else None)
            or core_team_lookup.get(display_core)
        )
        # Historical match evidence must outrank a short-lived local rating.
        # Local team_ratings can contain only one or two newly learned matches,
        # while the canonical/global replay may already contain 100+ fixtures.
        # Letting that sparse proxy run first collapses mature clubs toward 1500
        # and erases real favourite/underdog differences.
        if isinstance(record, dict):
            try:
                has_history = int(record.get("matches") or 0) > 0 and bool(record.get("last_match_at"))
            except (TypeError, ValueError):
                has_history = False
            if has_history:
                return record, "global_elo"

        # For newly scheduled clubs without verified global match history, a
        # learned local attack/defence profile is still better than a neutral
        # registry seed. Its contribution remains sample-shrunk downstream.
        proxy = local_proxy_record(team_key, display_name)
        if proxy is not None:
            return proxy, "dfis_learned_strength_estimate"
        if isinstance(record, dict):
            # A registry-only team is not a historical 1500-rated club. Prefer
            # a dated external reference when available; otherwise attach a
            # low-confidence competition prior so every newly discovered
            # schedule participant can enter the model immediately.
            ai_seed = (data.get("ai_team_strength_estimates") or {}).get(display_core)
            if isinstance(ai_seed, dict):
                seed_date = ai_seed.get("as_of") or datetime.now(timezone.utc).isoformat()
                return {
                    "name": display_name,
                    "rating": float(ai_seed.get("elo_rating") or DEFAULT_ELO),
                    "team_rating": float(ai_seed.get("elo_rating") or DEFAULT_ELO),
                    "league": current_override_for(display_name) or "",
                    "matches": 0,
                    "last_match_at": seed_date,
                    "league_last_match_at": None,
                    "rating_reliability_override": max(0.0, min(0.60, float(ai_seed.get("confidence") or 0.0))),
                    "rating_source": str(ai_seed.get("source") or "gemini_ai_estimate"),
                    "rating_as_of": seed_date,
                }, str(ai_seed.get("source") or "gemini_ai_estimate")
            external_seed = EXTERNAL_ELO_REFERENCE_SEEDS.get(display_core)
            if external_seed is not None:
                seed_date = external_seed["as_of"]
                return {
                    "name": display_name,
                    "rating": float(external_seed["rating"]),
                    "team_rating": float(external_seed["rating"]),
                    "league": current_override_for(display_name) or "",
                    "matches": 0,
                    "last_match_at": seed_date,
                    "league_last_match_at": None,
                    "rating_reliability_override": float(external_seed["reliability"]),
                    "rating_source": external_seed["source"],
                    "rating_as_of": seed_date,
                }, "external_reference_seed"
            league = current_override_for(display_name) or ""
            league_offset = _number((data.get("league_offsets") or {}).get(league)) or 0.0
            return {
                "name": display_name,
                "rating": DEFAULT_ELO + league_offset,
                "team_rating": DEFAULT_ELO,
                "league": league,
                "matches": 0,
                "last_match_at": None,
                "league_last_match_at": None,
                "rating_reliability_override": 0.20 if league else 0.10,
                "rating_source": "new_schedule_team_competition_prior",
            }, "new_schedule_team_competition_prior"
        # Dated third-party club-Elo snapshots are a temporary prior when the
        # internal historical archive has no record for a club. Keep the
        # source date and deliberately conservative confidence explicit;
        # subsequent completed matches replace this seed through normal replay.
        external_seed = EXTERNAL_ELO_REFERENCE_SEEDS.get(display_core)
        if external_seed is not None:
            seed_date = external_seed["as_of"]
            return {
                "name": display_name,
                "rating": float(external_seed["rating"]),
                "team_rating": float(external_seed["rating"]),
                "league": current_override_for(display_name) or "",
                "matches": 0,
                "last_match_at": seed_date,
                "league_last_match_at": None,
                "rating_reliability_override": float(external_seed["reliability"]),
                "rating_source": external_seed["source"],
                "rating_as_of": seed_date,
            }, "external_reference_seed"

        override = current_overrides.get(team_key) or core_current_overrides.get(display_core)
        known_leagues = set((data.get("league_offsets") or {}).keys())
        known_leagues.update(
            part for key in (data.get("league_pair_cross_games") or {})
            for part in str(key).split("|", 1)
        )
        if override:
            return {
                "name": display_name,
                "rating": DEFAULT_ELO,
                "team_rating": DEFAULT_ELO,
                "league": override,
                "matches": 0,
                "last_match_at": None,
                "league_last_match_at": None,
            }, "neutral_competition_prior"
        return None, "missing"

    home_record, home_record_source = resolve_record(home_key, home_team)
    away_record, away_record_source = resolve_record(away_key, away_team)
    if not isinstance(home_record, dict) or not isinstance(away_record, dict):
        return unchanged(
            "team_not_in_historical_database",
            home_team_found=isinstance(home_record, dict),
            away_team_found=isinstance(away_record, dict),
        )

    home_record_league = _league_key(str(home_record.get("league") or ""))
    away_record_league = _league_key(str(away_record.get("league") or ""))
    home_historical_league_source = (
        "historical_elo" if home_record_league else "current_domestic_override"
    )
    away_historical_league_source = (
        "historical_elo" if away_record_league else "current_domestic_override"
    )
    # A fresh current division may fill a missing Elo league label. It does not
    # pretend that the club had historical results in that division.
    home_historical_league = home_record_league or current_override_for(home_team)
    away_historical_league = away_record_league or current_override_for(away_team)
    home_current_league = current_override_for(home_team) or home_historical_league
    away_current_league = current_override_for(away_team) or away_historical_league
    home_rebased = home_current_league != home_historical_league
    away_rebased = away_current_league != away_historical_league

    target = _parse_datetime(target_date)
    if target is None:
        target = datetime.now(timezone.utc)

    # Never use a team's later results to score a historical prediction.
    home_last = _parse_datetime(home_record.get("last_match_at"))
    away_last = _parse_datetime(away_record.get("last_match_at"))
    if (
        (home_last is not None and home_last >= target)
        or (away_last is not None and away_last >= target)
    ):
        return unchanged("historical_target_would_use_future_elo_data")

    home_matches = max(0, int(home_record.get("matches") or 0))
    away_matches = max(0, int(away_record.get("matches") or 0))
    offsets = data.get("league_offsets") or {}
    pair_counts = data.get("league_pair_cross_games") or {}
    required_link_counts = []
    transition_link_counts: Dict[str, int] = {}
    transition_bridge_supports: Dict[str, int] = {}

    # Current domestic-division evidence should not flip from fully trusted to
    # completely disabled on day 181. Keep the existing 180-day full-confidence
    # window, then decay the historical assignment smoothly. Crucially, a cup
    # appearance must not refresh a domestic-division assignment.
    league_assignment_confidence: Dict[str, float] = {}
    league_assignment_age_days: Dict[str, Optional[float]] = {}
    league_assignment_source: Dict[str, str] = {}
    for side, record, override, historical_league in (
        ("home", home_record, current_override_for(home_team), home_historical_league),
        ("away", away_record, current_override_for(away_team), away_historical_league),
    ):
        if override:
            league_assignment_confidence[side] = 1.0
            league_assignment_age_days[side] = 0.0
            league_assignment_source[side] = "current_domestic_evidence"
            continue
        if not historical_league:
            league_assignment_confidence[side] = 0.0
            league_assignment_age_days[side] = None
            league_assignment_source[side] = "global_match_network_only"
            continue

        # Do not fall back to last_match_at: a cup/European appearance does not
        # prove that the club still belongs to its last recorded domestic league.
        league_last = _parse_datetime(record.get("league_last_match_at"))
        age_days = (
            max(0.0, (target - league_last).total_seconds() / 86400.0)
            if league_last is not None else float("inf")
        )
        if not math.isfinite(age_days):
            assignment_confidence = 0.0
        elif age_days <= LEAGUE_ASSIGNMENT_GRACE_DAYS:
            assignment_confidence = 1.0
        else:
            assignment_confidence = math.exp(
                -math.log(2.0)
                * (age_days - LEAGUE_ASSIGNMENT_GRACE_DAYS)
                / LEAGUE_ASSIGNMENT_HALF_LIFE_DAYS
            )

        league_assignment_confidence[side] = assignment_confidence
        league_assignment_age_days[side] = (
            round(age_days, 1) if math.isfinite(age_days) else None
        )
        league_assignment_source[side] = "historical_domestic_proxy"

        if (
            assignment_confidence < MIN_LEAGUE_ASSIGNMENT_CONFIDENCE
            and (not network_connected or league_last is None)
        ):
            return unchanged(
                "current_league_assignment_unreliable",
                stale_team=side,
                stale_historical_league=historical_league,
                days_since_last_domestic_match=(
                    round(age_days, 1) if math.isfinite(age_days) else None
                ),
                league_assignment_confidence=round(assignment_confidence, 4),
                home_current_league=home_current_league,
                away_current_league=away_current_league,
            )

    # A fresh current-division assignment from each club can bridge a missing
    # historical pair link through the known domestic pyramid. Never infer a
    # current tier from a stale historical label alone.
    both_current_assignments_fresh = bool(
        current_override_for(home_team) and current_override_for(away_team)
    )
    home_tier_info = _league_tier_info(home_current_league)
    away_tier_info = _league_tier_info(away_current_league)
    same_country_tier_pair = bool(
        both_current_assignments_fresh
        and home_tier_info
        and away_tier_info
        and home_tier_info[0] == away_tier_info[0]
        and home_tier_info[1] != away_tier_info[1]
    )
    # A team's latest dated domestic competition is already tracked in the
    # Elo record. Use it as a soft current-tier proxy when a live roster
    # assignment is missing; the confidence decays with age, so this does not
    # turn an old promotion/relegation label into permanent truth.
    tier_proxy_confidence = min(
        league_assignment_confidence["home"],
        league_assignment_confidence["away"],
    )
    same_country_tier_proxy_pair = bool(
        not same_country_tier_pair
        and home_tier_info
        and away_tier_info
        and home_tier_info[0] == away_tier_info[0]
        and home_tier_info[1] != away_tier_info[1]
        and tier_proxy_confidence >= MIN_TIER_PROXY_CONFIDENCE
    )
    tier_gap = (
        abs(home_tier_info[1] - away_tier_info[1])
        if same_country_tier_pair or same_country_tier_proxy_pair else 0
    )
    # A verified current cross-tier pair is useful even below the usual
    # eight-match club-Elo minimum. Sparse club ratings are shrunk later; the
    # fresh division hierarchy remains independent evidence.
    # Sparse ratings are not rejected by a binary sample threshold; their
    # contribution is continuously shrunk by team-age reliability below.

    # A club's current division feed can be stale or unavailable. For cup
    # matchups, retain a separately validated historical cross-league bridge:
    # the global Elo gap is still club-strength evidence even when the current
    # division label cannot be refreshed. This is deliberately independent of
    # the current-tier classifier and requires actual historical cup links.
    historical_home_tier_info = _league_tier_info(home_historical_league)
    historical_away_tier_info = _league_tier_info(away_historical_league)
    historical_tier_gap = (
        abs(historical_home_tier_info[1] - historical_away_tier_info[1])
        if (
            historical_home_tier_info
            and historical_away_tier_info
            and historical_home_tier_info[0] == historical_away_tier_info[0]
        ) else 0
    )
    historical_pair_key = (
        _league_pair_key(home_historical_league, away_historical_league)
        if home_historical_league and away_historical_league else ""
    )
    historical_pair_count = int(pair_counts.get(historical_pair_key) or 0)
    historical_bridge_support = (
        _widest_league_bridge_support(
            home_historical_league, away_historical_league, pair_counts
        ) if historical_pair_key else 0
    )
    historical_cross_league_pair = bool(
        home_historical_league
        and away_historical_league
        and home_historical_league != away_historical_league
        and historical_bridge_support > 0
    )
    transition_prior_sources: Dict[str, str] = {}

    # Rebase a promoted/relegated club using a direct bridge where available.
    # If both current assignments are fresh and belong to a documented same-
    # country pyramid, a missing bridge is handled by the tier-aware cup prior.
    for side, team_key, historical_league, current_league in (
        ("home", home_key, home_historical_league, home_current_league),
        ("away", away_key, away_historical_league, away_current_league),
    ):
        if historical_league == current_league:
            continue
        if not historical_league and network_connected:
            transition_prior_sources[side] = "connected_team_match_network"
            continue
        bridge_key = _league_pair_key(historical_league, current_league)
        bridge_count = int(pair_counts.get(bridge_key) or 0)
        bridge_support = _widest_league_bridge_support(
            historical_league, current_league, pair_counts
        )
        verified_current_tier_transition = bool(current_override_for(
            home_team if side == "home" else away_team
        )) and _same_country_tier_pair(
            historical_league, current_league
        )
        if bridge_support <= 0:
            if verified_current_tier_transition:
                transition_prior_sources[side] = "same_country_tier_hierarchy"
            else:
                return unchanged(
                    "current_league_transition_not_connected",
                    transition_team=side,
                    historical_league=historical_league,
                    current_league=current_league,
                    transition_pair_matches=bridge_count,
                )
        else:
            required_link_counts.append(bridge_support)
            transition_link_counts[side] = bridge_count
            transition_bridge_supports[side] = bridge_support
        if current_league not in offsets:
            if verified_current_tier_transition:
                transition_prior_sources.setdefault(side, "same_country_tier_hierarchy")
            else:
                return unchanged(
                    "current_league_offset_unavailable",
                    transition_team=side,
                    historical_league=historical_league,
                    current_league=current_league,
                )

    matchup_pair_key = ""
    matchup_pair_count = 0
    matchup_bridge_support = 0
    if home_current_league and away_current_league and home_current_league != away_current_league:
        matchup_pair_key = _league_pair_key(home_current_league, away_current_league)
        matchup_pair_count = int(pair_counts.get(matchup_pair_key) or 0)
        matchup_bridge_support = _widest_league_bridge_support(
            home_current_league, away_current_league, pair_counts
        )
        if matchup_bridge_support <= 0:
            if (
                not same_country_tier_pair
                and not same_country_tier_proxy_pair
                and not historical_cross_league_pair
                and not network_connected
                and home_record_source != "new_schedule_team_competition_prior"
                and away_record_source != "new_schedule_team_competition_prior"
                and home_record_source != "external_reference_seed"
                and away_record_source != "external_reference_seed"
                and home_record_source != "gemini_ai_estimate"
                and away_record_source != "gemini_ai_estimate"
            ):
                return unchanged(
                    "cross_league_network_disconnected",
                    league_pair=matchup_pair_key,
                    league_pair_cross_games=matchup_pair_count,
                    league_bridge_support=0,
                    historical_league_pair=historical_pair_key,
                    historical_league_pair_cross_games=historical_pair_count,
                    home_current_league=home_current_league,
                    away_current_league=away_current_league,
                )
        else:
            required_link_counts.append(matchup_bridge_support)

    # Division-offset support and historical club-bridge support are different
    # evidence sets. A promoted/relegated club's OLD division pairing cannot
    # calibrate the CURRENT division pairing of today's fixture.
    league_cross_games = data.get("league_cross_games") or {}
    home_league_offset_support = max(
        0, int(_number(league_cross_games.get(home_current_league)) or 0)
    )
    away_league_offset_support = max(
        0, int(_number(league_cross_games.get(away_current_league)) or 0)
    )
    league_offset_support = min(
        home_league_offset_support, away_league_offset_support
    )

    if historical_cross_league_pair and historical_bridge_support > 0:
        required_link_counts.append(historical_bridge_support)

    # A fresh current same-country tier assignment takes precedence. Only
    # bridge matches between the CURRENT pair (or offsets learned from current
    # divisions) may replace the structural hierarchy prior.
    if same_country_tier_pair:
        # Only direct historical fixtures between these exact current
        # divisions calibrate this pair. A widest-path bridge through other
        # divisions, or league-wide offset samples from unrelated opponents,
        # is not pair-specific evidence.
        current_pair_evidence = matchup_pair_count
        if current_pair_evidence > 0:
            weakest_link_count = current_pair_evidence
            cross_confidence = min(
                0.75,
                current_pair_evidence / (current_pair_evidence + 6.0),
            )
            cross_confidence_source = "direct_cup_bridge"
        else:
            weakest_link_count = 0
            cross_confidence = 0.55
            cross_confidence_source = "same_country_tier_hierarchy"
    elif required_link_counts:
        weakest_link_count = min(required_link_counts)
        cross_confidence = min(
            0.75,
            weakest_link_count / (weakest_link_count + 6.0),
        )
        if cross_confidence < 0.15:
            if same_country_tier_proxy_pair:
                # A dated tier proxy is weaker than a fresh current roster
                # assignment; retain its age-based confidence.
                cross_confidence = 0.55 * tier_proxy_confidence
                cross_confidence_source = "dated_domestic_tier_proxy_fallback"
            else:
                return unchanged(
                    "cross_league_evidence_insufficient",
                    weakest_required_pair_matches=weakest_link_count,
                    required_pair_matches=required_link_counts,
                    home_current_league=home_current_league,
                    away_current_league=away_current_league,
                )
        else:
            cross_confidence_source = "direct_cup_bridge"
    elif same_country_tier_proxy_pair:
        weakest_link_count = 0
        cross_confidence = 0.55 * tier_proxy_confidence
        cross_confidence_source = "dated_domestic_tier_proxy"
    elif network_connected and home_current_league != away_current_league:
        weakest_link_count = 0
        cross_confidence = 0.65
        cross_confidence_source = "connected_team_match_network"
    elif (
        home_record_source == "external_reference_seed"
        or away_record_source == "external_reference_seed"
        or home_record_source == "new_schedule_team_competition_prior"
        or away_record_source == "new_schedule_team_competition_prior"
    ):
        weakest_link_count = 0
        cross_confidence = 0.30
        cross_confidence_source = "low_confidence_new_schedule_team_prior"
    else:
        weakest_link_count = 0
        cross_confidence = 1.0
        cross_confidence_source = "same_league_or_network"

    def effective_rating(
        record: Dict[str, Any],
        historical: str,
        current: str,
        assignment_confidence: float,
        rating_reliability: float,
        display_side: str,
    ) -> Optional[float]:
        raw_team_rating = _number(record.get("team_rating"))
        if raw_team_rating is None:
            published_rating = _number(record.get("rating"))
            if published_rating is None:
                return None
            historical_offset = _number(offsets.get(historical))
            raw_team_rating = published_rating - (historical_offset or 0.0)
        # Hierarchical Elo shrinkage (MatchLab-style): domestic club ratings
        # are noisy estimates of deviation from their league's 1500 baseline.
        # Shrink that deviation by sample size and recency before comparing
        # clubs across divisions. The current-division prior below remains an
        # independent source of evidence and is not shrunk with club samples.
        raw_team_rating = DEFAULT_ELO + (
            raw_team_rating - DEFAULT_ELO
        ) * max(0.0, min(1.0, rating_reliability))
        current_offset = _number(offsets.get(current))
        # For a fresh, verified cross-tier matchup, a league-wide offset
        # learned against unrelated divisions is not evidence for this exact
        # pair. Without direct pair results, use the structural hierarchy
        # prior on a common club-rating scale instead of importing that offset.
        if same_country_tier_pair and matchup_pair_count <= 0:
            current_offset = 0.0
        if current != historical and current_offset is None:
            current_key = home_key if display_side == "home" else away_key
            verified_tier_transition = (
                bool(current_override_for(
                    home_team if display_side == "home" else away_team
                ))
                and _same_country_tier_pair(historical, current)
            )
            if verified_tier_transition or network_connected:
                current_offset = 0.0
            else:
                return None
        # If the last known domestic division is old, shrink its league-level
        # offset toward neutral instead of treating it as today's division.
        return raw_team_rating + (current_offset or 0.0) * assignment_confidence

    home_conf = _team_age_reliability(home_record, target)
    away_conf = _team_age_reliability(away_record, target)
    home_rating = effective_rating(
        home_record, home_historical_league, home_current_league,
        league_assignment_confidence["home"], home_conf, "home",
    )
    away_rating = effective_rating(
        away_record, away_historical_league, away_current_league,
        league_assignment_confidence["away"], away_conf, "away",
    )
    if home_rating is None or away_rating is None:
        return unchanged(
            "current_league_rating_rebase_unavailable",
            home_historical_league=home_historical_league,
            away_historical_league=away_historical_league,
            home_current_league=home_current_league,
            away_current_league=away_current_league,
        )

    # Keep team-rating freshness separate from division-label freshness. A
    # stale league assignment must not erase a well-supported club Elo gap.
    # Club sample size and recency have already shrunk each rating toward
    # the 1500 baseline in effective_rating(). Do not multiply the same
    # reliability into the prior weight a second time. The remaining pair
    # confidence represents only current-division label freshness; missing
    # labels do not erase a valid historical match-network connection.
    pair_confidence = 1.0
    home_league_freshness = league_assignment_confidence["home"]
    away_league_freshness = league_assignment_confidence["away"]
    available_assignment_confidence = [
        value for value in (home_league_freshness, away_league_freshness)
        if value > 0.0
    ]
    if available_assignment_confidence:
        pair_confidence *= min(available_assignment_confidence)

    local_lookup = build_team_record_lookup(
        local_ratings,
        aliases=aliases,
    )
    local_home = local_lookup.get(home_key) or {}
    local_away = local_lookup.get(away_key) or {}
    local_confidence = 0.5 * (
        _local_rating_reliability(local_home)
        + _local_rating_reliability(local_away)
    )

    prior_weight = ELO_BASE_WEIGHT * (1.0 - 0.65 * local_confidence)
    gap = home_rating - away_rating

    tier_goal_diff_prior = None
    tier_goal_diff_blend_weight = 0.0
    tier_overlap_discount = 1.0
    tier_prior_conflict_discount = 1.0
    base_goal_diff = home_lambda - away_lambda
    target_goal_diff = base_goal_diff

    use_current_tier_prior = (
        same_country_tier_pair and both_current_assignments_fresh and tier_gap > 0
    )
    use_historical_cross_league_prior = (
        not use_current_tier_prior and historical_cross_league_pair
    )
    use_historical_tier_proxy_prior = (
        not use_current_tier_prior
        and not use_historical_cross_league_prior
        and same_country_tier_proxy_pair
    )
    # Apply the club-strength prior to ordinary same-league fixtures too.
    # Previously those matches fell through to a capped share-only Elo shift,
    # so a large favourite gap could not raise the favourite's scoring mean
    # or the total expected-goals budget.
    use_same_league_prior = (
        not use_current_tier_prior
        and not use_historical_cross_league_prior
        and not use_historical_tier_proxy_prior
        and bool(home_current_league)
        and home_current_league == away_current_league
    )
    use_connected_network_prior = (
        not use_current_tier_prior
        and not use_historical_cross_league_prior
        and not use_historical_tier_proxy_prior
        and not use_same_league_prior
        and network_connected
    )
    # Diagnostics are also returned for the conservative unlinked-network
    # fallback, which does not enter the calibrated goal-difference branch.
    fitted_home_goal_difference_intercept = 0.0
    home_advantage_used = 0.0
    home_advantage_source = "not_applicable_unlinked_cross_country"
    if (
        use_current_tier_prior
        or use_historical_cross_league_prior
        or use_historical_tier_proxy_prior
        or use_same_league_prior
        or use_connected_network_prior
    ):
        if use_current_tier_prior:
            country = home_tier_info[0]
            blend_confidence = min(
                league_assignment_confidence["home"],
                league_assignment_confidence["away"],
            )
            prior_source = "fresh_current_tier_pair"
            # A verified domestic tier is independent evidence. Sparse club
            # histories must not weaken it: those individual ELO deviations
            # have already been shrunk toward 1500 above. Only direct results
            # between these exact current divisions may strengthen calibration.
            blend_base = CURRENT_TIER_PRIOR_BLEND_BASE
            blend_max = CURRENT_TIER_PRIOR_BLEND_MAX
        elif use_historical_cross_league_prior:
            # Use a country-specific fit only when both historical league
            # labels belong to that same domestic pyramid; otherwise use the
            # globally validated cross-league cup fit.
            country = (
                historical_home_tier_info[0]
                if (
                    historical_home_tier_info
                    and historical_away_tier_info
                    and historical_home_tier_info[0] == historical_away_tier_info[0]
                ) else "default"
            )
            # A direct bridge with >=8 historical cross-league matches and
            # >=100 matches for each club is strong evidence about intrinsic
            # club strength. In that mature-sample case, do not let an old
            # domestic-division label erase the cross-league Elo signal.
            mature_bridge = (
                historical_pair_count >= 8
                and min(home_matches, away_matches) >= 100
            )
            blend_confidence = 1.0 if mature_bridge else pair_confidence
            prior_source = "historical_cross_league_bridge"
            blend_base = CROSS_LEAGUE_ELO_GOAL_DIFF_BLEND_BASE
            blend_max = CROSS_LEAGUE_ELO_GOAL_DIFF_BLEND_MAX
        elif use_historical_tier_proxy_prior:
            # Infer the current tier from recent domestic match history rather
            # than requiring a manually curated roster entry for every club.
            # The min assignment confidence is the proxy's reliability weight.
            country = home_tier_info[0]
            blend_confidence = tier_proxy_confidence
            prior_source = "dated_domestic_tier_proxy"
            # Historical tier inference is weaker than a verified current
            # assignment and must never dominate observed squad/form signals.
            blend_base = 0.20
            blend_max = 0.40
        elif use_same_league_prior:
            # Same-competition clubs share a common historical rating scale.
            country = (
                home_tier_info[0]
                if home_tier_info and away_tier_info
                and home_tier_info[0] == away_tier_info[0]
                else "default"
            )
            blend_confidence = pair_confidence
            prior_source = "same_league_intrinsic_strength"
            blend_base = SAME_LEAGUE_ELO_GOAL_DIFF_BLEND_BASE
            blend_max = SAME_LEAGUE_ELO_GOAL_DIFF_BLEND_MAX
        else:
            # Historical match edges connect the clubs despite missing league
            # labels. Use a smaller blend and let sample reliability shrink it.
            country = "default"
            blend_confidence = pair_confidence
            prior_source = "connected_team_match_network"
            blend_base = 0.35
            blend_max = 0.60

        slope, intercept = CROSS_LEAGUE_ELO_GOAL_DIFF_PARAMS.get(
            country, CROSS_LEAGUE_ELO_GOAL_DIFF_PARAMS["default"]
        )
        fitted_home_goal_difference_intercept = intercept
        # If the two current divisions have no mature direct bridge, their
        # documented tier gap supplies a bounded structural prior. Each direct
        # cross-tier result gradually replaces this prior, avoiding double count.
        # The Elo gap already contains learned league offsets. For a fresh
        # current-tier pair, only evidence about those CURRENT divisions may
        # replace the structural tier prior. Old-division bridges and a
        # promotion transition are valid club-history evidence, but do not
        # calibrate a different current division pair.
        if use_current_tier_prior:
            # Only actual matches between these exact current divisions can
            # calibrate their structural tier gap. Indirect league paths and
            # league-wide offset samples may be useful for other Elo tasks,
            # but are not evidence about this specific division pairing.
            bridge_evidence_count = matchup_pair_count
        else:
            bridge_evidence_count = max(
                [
                    matchup_bridge_support,
                    historical_bridge_support,
                    *transition_bridge_supports.values(),
                    league_offset_support,
                ],
                default=0,
            )
        tier_gap_bridge_confidence = min(1.0, bridge_evidence_count / 8.0)
        tier_gap_rating_adjustment = 0.0
        tier_gap_structural_rating_prior = 0.0
        tier_gap_observed_league_offset_gap = 0.0
        if use_current_tier_prior or use_historical_tier_proxy_prior:
            signed_tier_gap = away_tier_info[1] - home_tier_info[1]
            tier_gap_structural_rating_prior = (
                signed_tier_gap * DOMESTIC_TIER_ELO_EQUIVALENT
            )
            # The gap already includes current division offsets, attenuated by
            # assignment freshness in effective_rating(). Reconcile that
            # applied offset with the structural prior instead of double-
            # counting it: at low evidence, lean on hierarchy; as cup evidence
            # matures, retain the observed offset and remove the hierarchy
            # correction entirely.
            tier_gap_observed_league_offset_gap = (
                0.0
                if use_current_tier_prior and matchup_pair_count <= 0
                else (
                    (_number(offsets.get(home_current_league)) or 0.0)
                    * league_assignment_confidence["home"]
                    - (_number(offsets.get(away_current_league)) or 0.0)
                    * league_assignment_confidence["away"]
                )
            )
            tier_gap_rating_adjustment = (
                tier_gap_structural_rating_prior
                - tier_gap_observed_league_offset_gap
            ) * (1.0 - tier_gap_bridge_confidence)
        effective_elo_gap_for_prior = gap + tier_gap_rating_adjustment
        # The fitted regression intercept mostly represents the historical
        # home-field effect. The app already passes the fixture's venue split
        # from its competition baseline (home, away-hosted or neutral), so do
        # not reuse a generic home intercept for every fixture.
        supplied_venue_advantage = _number(home_advantage_goal_diff)
        if supplied_venue_advantage is None:
            home_advantage_used = intercept
            home_advantage_source = "elo_fit_intercept_legacy"
        else:
            home_advantage_used = max(-1.0, min(1.0, supplied_venue_advantage))
            home_advantage_source = "fixture_venue_baseline"
        tier_goal_diff_prior = home_advantage_used + slope * effective_elo_gap_for_prior
        if use_current_tier_prior:
            # Do not use the individual clubs' match counts here. The current
            # tier pair is verified from dated domestic evidence, and the
            # structural prior remains useful precisely when a club lacks
            # enough individual results to form a reliable ELO rating.
            calibrated_blend = (
                blend_base
                + (blend_max - blend_base) * tier_gap_bridge_confidence
            )
        else:
            min_team_sample = min(home_matches, away_matches)
            sample_strength = min(1.0, min_team_sample / 120.0)
            calibrated_blend = blend_base + (blend_max - blend_base) * sample_strength
        # Global Elo and local ratings partly learn the same match outcomes.
        # Shrink, but never erase, the independent prior as local ratings mature.
        tier_overlap_discount = max(
            0.65,
            1.0 - CROSS_LEAGUE_LOCAL_OVERLAP_DISCOUNT * local_confidence,
        )
        # If the already-built pre-match lambdas (recent form, player/lineup
        # context, fatigue and matchup evidence) point against the structural
        # tier prior, shrink that prior further. This lets a strong lower-tier
        # XI or a heavily rotated top-tier side retain its evidence-backed edge.
        if use_current_tier_prior or use_historical_tier_proxy_prior:
            if base_goal_diff * tier_goal_diff_prior < 0.0:
                conflict_strength = abs(base_goal_diff) / (abs(base_goal_diff) + 0.60)
                # A disagreement is meaningful only to the extent that the
                # incoming lambdas have independent, usable evidence behind
                # them. Sparse form or missing XI data must not veto a verified
                # division gap; a well-supported recent-form/H2H signal can.
                tier_prior_conflict_discount = max(
                    0.25,
                    1.0
                    - TIER_PRIOR_CONFLICT_EVIDENCE_COEFFICIENT
                    * conflict_strength
                    * base_goal_diff_confidence_value,
                )
        tier_goal_diff_blend_weight = (
            calibrated_blend
            * blend_confidence
            * tier_overlap_discount
            * tier_prior_conflict_discount
        )
        target_goal_diff = (
            base_goal_diff
            + tier_goal_diff_blend_weight * (tier_goal_diff_prior - base_goal_diff)
        )
        # The Elo prior predicts a goal difference, not a fixed total-goals
        # budget. Apply a symmetric log-strength shift to both scoring means:
        # the stronger club's lambda rises and the weaker club's falls. This
        # lets a large, evidence-backed mismatch express itself in both sides'
        # expected scoring rates instead of merely reallocating a capped total.
        target_goal_diff = max(
            -CROSS_LEAGUE_ELO_GOAL_DIFF_MAX_ABS,
            min(CROSS_LEAGUE_ELO_GOAL_DIFF_MAX_ABS, target_goal_diff),
        )

        def goal_difference_at_shift(shift: float) -> float:
            return (
                home_lambda * math.exp(shift)
                - away_lambda * math.exp(-shift)
            )

        lo_shift, hi_shift = -2.0, 2.0
        for _ in range(80):
            mid_shift = 0.5 * (lo_shift + hi_shift)
            if goal_difference_at_shift(mid_shift) < target_goal_diff:
                lo_shift = mid_shift
            else:
                hi_shift = mid_shift
        log_shift = 0.5 * (lo_shift + hi_shift)
        adjusted_home = max(0.20, home_lambda * math.exp(log_shift))
        adjusted_away = max(0.20, away_lambda * math.exp(-log_shift))

        adjustment_method = (
            "global_elo_tier_goal_difference"
            if use_current_tier_prior or use_historical_tier_proxy_prior
            else (
                "global_elo_cross_league_goal_difference_direct_bridge"
                if use_historical_cross_league_prior
                else "global_elo_same_league_goal_difference"
            )
        )
    else:
        log_shift = (
            ELO_LOG_GOAL_COEFFICIENT
            * (gap / 800.0)
            * pair_confidence
            * prior_weight
            * cross_confidence
        )
        log_shift = max(-MAX_LOG_LAMBDA_SHIFT, min(MAX_LOG_LAMBDA_SHIFT, log_shift))

        # Unlinked cross-country fixtures retain a conservative share-only fallback.
        base_log_odds = math.log(max(1e-9, home_lambda) / max(1e-9, away_lambda))
        shifted_log_odds = max(-12.0, min(12.0, base_log_odds + 2.0 * log_shift))
        home_share = 1.0 / (1.0 + math.exp(-shifted_log_odds))
        adjusted_home = base_total * home_share
        adjusted_away = base_total - adjusted_home
        target_goal_diff = adjusted_home - adjusted_away
        adjustment_method = "legacy_bounded_elo_log_shift"

    diagnostics = {
        "version": ELO_VERSION,
        "applied": abs(log_shift) > 1e-9,
        "reason": "applied" if abs(log_shift) > 1e-9 else "neutral_elo_gap",
        "home_elo": round(home_rating, 1),
        "away_elo": round(away_rating, 1),
        "home_historical_elo": round(float(home_record.get("rating") or DEFAULT_ELO), 1),
        "away_historical_elo": round(float(away_record.get("rating") or DEFAULT_ELO), 1),
        "elo_gap": round(gap, 1),
        "effective_elo_gap_for_prior": round(
            gap + (tier_gap_rating_adjustment if tier_goal_diff_prior is not None else 0.0), 1
        ),
        "tier_gap_rating_adjustment": round(
            tier_gap_rating_adjustment if tier_goal_diff_prior is not None else 0.0, 1
        ),
        "tier_gap_structural_rating_prior": round(
            tier_gap_structural_rating_prior if tier_goal_diff_prior is not None else 0.0, 1
        ),
        "tier_gap_observed_league_offset_gap": round(
            tier_gap_observed_league_offset_gap if tier_goal_diff_prior is not None else 0.0, 1
        ),
        "tier_gap_league_offset_support": (
            league_offset_support if tier_goal_diff_prior is not None else 0
        ),
        "tier_gap_bridge_confidence": round(
            tier_gap_bridge_confidence if tier_goal_diff_prior is not None else 0.0, 4
        ),
        "home_elo_record_source": home_record_source,
        "away_elo_record_source": away_record_source,
        "home_historical_league_source": home_historical_league_source,
        "away_historical_league_source": away_historical_league_source,
        "home_matches": home_matches,
        "away_matches": away_matches,
        "home_historical_league": home_historical_league,
        "away_historical_league": away_historical_league,
        "home_league": home_current_league,
        "away_league": away_current_league,
        "home_current_league": home_current_league,
        "away_current_league": away_current_league,
        "home_league_rebased": home_rebased,
        "away_league_rebased": away_rebased,
        "home_reliability": round(home_conf, 4),
        "away_reliability": round(away_conf, 4),
        "home_elo_sample_reliability": round(home_conf, 4),
        "away_elo_sample_reliability": round(away_conf, 4),
        "elo_sample_shrinkage_method": "league_baseline_1500_sample_and_recency",
        "club_rating_sample_reliability_applied_once": True,
        "pair_blend_confidence_source": "league_assignment_freshness_and_bridge_evidence",
        "cross_league_confidence": round(cross_confidence, 4),
        "cross_league_confidence_source": cross_confidence_source,
        "league_pair_cross_games": matchup_pair_count,
        "league_bridge_support": matchup_bridge_support,
        "historical_league_bridge_support": historical_bridge_support,
        "network_connected": network_connected,
        "home_network_component_size": int(home_network.get("component_size") or 0),
        "away_network_component_size": int(away_network.get("component_size") or 0),
        "same_country_tier_pair": same_country_tier_pair,
        "same_country_tier_proxy_pair": same_country_tier_proxy_pair,
        "tier_proxy_confidence": round(tier_proxy_confidence, 4),
        "historical_cross_league_pair": historical_cross_league_pair,
        "historical_cross_league_cup_pair": historical_cross_league_pair,
        "historical_league_pair": historical_pair_key,
        "historical_league_pair_cross_games": historical_pair_count,
        "historical_domestic_tier_gap": historical_tier_gap,
        "club_strength_prior_source": (
            "fresh_current_tier_pair" if use_current_tier_prior
            else (
                "historical_cross_league_bridge" if use_historical_cross_league_prior
                else (
                    "dated_domestic_tier_proxy" if use_historical_tier_proxy_prior
                    else ("same_league_intrinsic_strength" if use_same_league_prior else None)
                )
            )
        ),
        "same_league_strength_prior": use_same_league_prior,
        "connected_network_strength_prior": use_connected_network_prior,
        "cup_goal_diff_prior_source": (
            "fresh_current_tier_pair" if use_current_tier_prior
            else (
                "historical_cross_league_bridge" if use_historical_cross_league_prior
                else ("dated_domestic_tier_proxy" if use_historical_tier_proxy_prior else None)
            )
        ),
        "home_domestic_tier": home_tier_info[1] if home_tier_info else None,
        "away_domestic_tier": away_tier_info[1] if away_tier_info else None,
        "domestic_tier_gap": tier_gap,
        "transition_prior_sources": transition_prior_sources,
        "adjustment_method": adjustment_method,
        "club_elo_goal_diff_prior": (
            round(tier_goal_diff_prior, 4) if tier_goal_diff_prior is not None else None
        ),
        "cup_elo_goal_diff_prior": (
            round(tier_goal_diff_prior, 4) if tier_goal_diff_prior is not None else None
        ),
        "base_goal_difference": round(base_goal_diff, 4),
        "base_goal_diff_confidence": round(base_goal_diff_confidence_value, 4),
        "tier_prior_blend_policy": (
            "verified_current_tier_pair_direct_bridge_support"
            if use_current_tier_prior else "team_sample_strength"
        ),
        "target_goal_difference": round(target_goal_diff, 4),
        "pair_blend_confidence": round(pair_confidence, 4),
        "club_strength_blend_weight": round(tier_goal_diff_blend_weight, 4),
        "cup_goal_diff_blend_weight": round(tier_goal_diff_blend_weight, 4),
        "tier_prior_conflict_discount": round(tier_prior_conflict_discount, 4),
        "current_evidence_opposes_tier_prior": bool(
            tier_goal_diff_prior is not None
            and base_goal_diff * tier_goal_diff_prior < 0.0
        ),
        "transition_bridge_matches": transition_link_counts,
        "transition_bridge_path_support": transition_bridge_supports,
        "weakest_required_pair_matches": weakest_link_count,
        "home_league_freshness": round(home_league_freshness, 4),
        "away_league_freshness": round(away_league_freshness, 4),
        "home_league_assignment_confidence": round(league_assignment_confidence["home"], 4),
        "away_league_assignment_confidence": round(league_assignment_confidence["away"], 4),
        "home_league_assignment_age_days": league_assignment_age_days["home"],
        "away_league_assignment_age_days": league_assignment_age_days["away"],
        "home_league_assignment_source": league_assignment_source["home"],
        "away_league_assignment_source": league_assignment_source["away"],
        "tier_local_overlap_discount": round(tier_overlap_discount, 4),
        "club_strength_local_overlap_discount": round(tier_overlap_discount, 4),
        "local_rating_reliability": round(local_confidence, 4),
        "prior_weight": round(prior_weight, 4),
        "lambda_log_shift": round(log_shift, 5),
        "lambda_home_before": round(home_lambda, 5),
        "lambda_away_before": round(away_lambda, 5),
        "fitted_home_goal_difference_intercept": round(fitted_home_goal_difference_intercept, 5),
        "home_advantage_goal_diff_used": round(home_advantage_used, 5),
        "home_advantage_goal_diff_source": home_advantage_source,
        "lambda_home_after": round(adjusted_home, 5),
        "lambda_away_after": round(adjusted_away, 5),
        "total_goals_before": round(base_total, 6),
        "total_goals_after": round(adjusted_home + adjusted_away, 6),
        "total_goals_change": round(adjusted_home + adjusted_away - base_total, 6),
    }
    return {
        "lambda_home": adjusted_home,
        "lambda_away": adjusted_away,
        "diagnostics": diagnostics,
    }
