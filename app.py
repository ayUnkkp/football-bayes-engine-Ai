import os
import re
import html
import math
import json
import gc
import asyncio
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, asdict, replace
from datetime import datetime, timezone, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import httpx
from ml_engine import (apply_residual_model, train_residual_model,
                       apply_probability_calibrator, train_probability_calibrator)
from ml_training_cache import train_models_cached
from matchup_backtest import evaluate_opponent_matchup_rows
from probability_backtest import evaluate_probability_archive
from form_adjustment import calculate_recent_form_lambdas
from match_context import (
    apply_pre_match_context, team_schedule_context, neutral_site_goal_baselines,
    resolve_venue_advantage_side,
)
from bayesian_evidence import reconcile_cumulative_counter, reconcile_delayed_goal_sot, reconcile_shot_sot_counters
from learning_queue import finished_matches_pending_learning
from comeback_momentum import comeback_features
from competition_rounds import CUP_COMPETITION_SLUGS, extract_cup_round_label
from lead_fragility import lead_fragility_features
from snapshot_persistence import ensure_successful_writes
from team_identity import (
    build_team_alias_map, canonical_team_key, canonical_team_name,
    merge_team_rating_rows, normalize_team_name,
)
from team_lifecycle import (
    football_season_window, is_domestic_tier_slug,
    observed_name_matches_identity, provider_identity_cache_key,
    scheduled_fixture_team_payloads,
)
from live_update_scheduler import (
    select_automatic_live_update,
    build_live_update_batches,
    select_unseen_event_batch,
    events_from_snapshots,
    unreported_events_from_snapshots,
    reported_event_identity_keys,
    event_identity_key,
    reconcile_score_from_events,
    reconcile_clock_from_events,
    synthesize_yellow_card_events,
    synthesize_missing_goal_events,
    is_halftime_status,
)
from update_priority import ManualPriorityGate, select_model_refresh_batch
from player_performance import extract_player_match_performances, build_archived_player_profiles
from global_elo import (ELO_VERSION, build_global_elo_ratings, apply_global_elo_lambda_adjustment,
                        build_team_record_lookup, merge_external_elo_results, normalize_history_elo_results,
                        normalize_team_key, global_elo_cache_needs_refresh,
                        team_strength_factor_from_elo, historical_match_snapshot_key)
from opponent_learning import build_opponent_strength_context, condition_process_evidence
from tactical_matchup import build_tactical_matchup_context, build_tactical_matchup_learning_record
from recent_form_utils import (
    DOMESTIC_SCHEDULE_SLUGS, SCHEDULE_SLUG_TO_ELO_LEAGUE,
    related_recent_schedule_slugs, elo_league_for_schedule_slug,
    competition_slug_from_label, recent_fixture_key, recent_competition_weight,
    is_recent_domestic_assignment_fresh, schedule_event_competition_slug,
    resolve_espn_team_id_from_payload, espn_team_lookup_query_variants,
    current_domestic_elo_league_for_team, find_matching_team_competitor,
    team_names_equivalent,
)
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="DFIS Football Narrative Engine", version="4.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# One in-process scheduled tick at a time. The HTTP cron endpoint only
# acknowledges the trigger; the same full tick continues in the server event loop.
_DFIS_SCHEDULED_TICK_TASK: Optional[asyncio.Task] = None

# Manual operations queue ahead of future automatic ticks. An active tick yields
# only after the current match's writes finish; no database write is interrupted.
# The gate is worker-local; auto_dedupe_key remains the cross-worker DB safeguard.
_match_update_gate = ManualPriorityGate()

# Keep one complete mutable working set for the serialized update paths.
# This is an internal server cache only: the browser's one-shot UI loading and
# Supabase response payloads are unchanged. Updates made by the tick/force/
# bootstrap/backfill paths are written through into these same dictionaries.
_DFIS_LIVE_DATA_CACHE: Optional[Tuple[Dict[str, dict], Dict[str, List[dict]], Dict[str, dict]]] = None
_DFIS_LIVE_DATA_CACHE_AT: Optional[datetime] = None
_DFIS_LIVE_DATA_CACHE_LOCK = asyncio.Lock()
# The complete mutable working set is refreshed in the Europe/Rome nightly window.
# Per-match writes are applied to this cache during the day; live polling should
# not repeatedly decode the 5,000-row archive and historical snapshots.
_DFIS_LIVE_DATA_CACHE_TTL = timedelta(hours=26)
_DFIS_NIGHTLY_ATTEMPT_DATE: Optional[str] = None

# Re-score only fixtures whose saved prematch Elo diagnostic is older than the
# running model. Scan the 3-day schedule once per model version, then drain a
# small worker-local batch on each tick to keep Render responsive.
_DFIS_MODEL_REFRESH_TARGET_VERSION: Optional[str] = None
_DFIS_MODEL_REFRESH_PENDING_IDS: set = set()
_DFIS_MODEL_REFRESH_ATTEMPT_AT: Dict[str, datetime] = {}
_DFIS_MODEL_REFRESH_LAST_STARTED_AT: Optional[datetime] = None
_DFIS_MODEL_REFRESH_BATCH_SIZE = 1
_DFIS_MODEL_REFRESH_MIN_INTERVAL = timedelta(minutes=5)
_DFIS_MODEL_REFRESH_HORIZON = timedelta(days=3)

# Lineup probes have their own throttle. They must never write matches_history.last_pred_at,
# because that timestamp is also the six-hour pre-match prediction scheduler clock.
_LINEUP_PROBE_LAST_AT: Dict[str, datetime] = {}
_LINEUP_PROBE_INTERVAL = timedelta(minutes=1)

# A scoreboard-facts lane that remains available while the heavier AI tick runs.
# This lane only patches match status/score/clock; it never touches prediction cadence.
_DFIS_FAST_LIVE_FACT_LOCK = asyncio.Lock()
_DFIS_FAST_LIVE_FACT_TASK: Optional[asyncio.Task] = None
_DFIS_FAST_LIVE_FACT_LAST_AT: Dict[str, datetime] = {}
_DFIS_FAST_LIVE_FACT_INTERVAL = timedelta(seconds=60)

SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = os.getenv("SUPABASE_SERVICE_KEY") or os.getenv("SUPABASE_KEY", "")
PREMATCH_ENV_MIXTURE_ENABLED = os.getenv("DFIS_PREMATCH_ENV_MIXTURE", "true").strip().lower() not in {"0", "false", "no", "off"}
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

LEAGUES = [
    ("eng.1", "英超"),
    ("esp.1", "西甲"),
    ("ita.1", "意甲"),
    ("ger.1", "德甲"),
    ("fra.1", "法甲"),
    ("uefa.champions", "欧冠"),
    ("uefa.europa", "欧联"),
]

EXTRA_LEAGUES = [
    ("uefa.europa.conf", "欧协联"),
    ("eng.fa", "足总杯"),
    ("eng.league_cup", "英联杯"),
    ("esp.copa_del_rey", "国王杯"),
    ("ita.coppa_italia", "意大利杯"),
    ("ger.dfb_pokal", "德国杯"),
    ("fra.coupe_de_france", "法国杯"),
]

# All 14 configured competitions are polled by the automatic scheduler.
# Keep the original LEAGUES / EXTRA_LEAGUES groups for clear configuration.
SCHEDULED_LEAGUES = LEAGUES + EXTRA_LEAGUES
ALL_SEARCH_LEAGUES = SCHEDULED_LEAGUES
LEAGUE_CN_TO_SLUG = {cn: slug for slug, cn in ALL_SEARCH_LEAGUES}

ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
ESPN_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.espn.com/",
}

# Process-local cache prevents repeated athlete requests on every live tick.
_PLAYER_PROFILE_CACHE: Dict[str, Tuple[datetime, Dict[str, Any]]] = {}
_PLAYER_PROFILE_CACHE_TTL = timedelta(hours=18)
# Negative caching prevents repeated Supabase/ESPN lookups for players whose
# season statistics are unavailable. A per-player lock collapses concurrent
# requests from overlapping match jobs into one lookup.
_PLAYER_PROFILE_NEGATIVE_CACHE: Dict[str, datetime] = {}
_PLAYER_PROFILE_NEGATIVE_CACHE_TTL = timedelta(hours=6)
_PLAYER_PROFILE_FETCH_LOCKS: Dict[str, asyncio.Lock] = {}
# Cup round labels are display metadata; cache positive/negative ESPN summary lookups.
_CUP_ROUND_LABEL_CACHE: Dict[str, Tuple[datetime, Optional[str]]] = {}
_CUP_ROUND_LABEL_CACHE_TTL = timedelta(hours=12)
_TEAM_ROSTER_CACHE: Dict[str, Tuple[datetime, Dict[str, str]]] = {}
_TEAM_SCHEDULE_CACHE: Dict[str, Tuple[datetime, List[Dict[str, Any]]]] = {}
_TEAM_SCHEDULE_CACHE_TTL = timedelta(minutes=20)
_TEAM_SCHEDULE_CACHE_LOCKS: Dict[str, asyncio.Lock] = {}
_TEAM_ID_CACHE: Dict[str, Tuple[datetime, str]] = {}
_TEAM_ID_CACHE_POSITIVE_TTL = timedelta(hours=12)
_TEAM_ID_CACHE_NEGATIVE_TTL = timedelta(minutes=10)

# Football crest assets are metadata-only and isolated from prediction/learning.
_FOOTBALL_LOGO_CACHE: Dict[str, Tuple[datetime, str]] = {}
_FOOTBALL_LOGO_CACHE_TTL = timedelta(days=30)
_FOOTBALL_LOGO_BUCKET = "dfis-football-assets"
# Historical crest repair is metadata-only and runs at most every 6 hours.
_DFIS_LOGO_BACKFILL_LAST_AT: Optional[datetime] = None
_DFIS_LOGO_BACKFILL_TTL = timedelta(hours=6)


# Provider identity and domestic-tier metadata are deliberately separate from
# the prediction/learning caches. A short TTL avoids per-tick Supabase reads.
_TEAM_PROVIDER_IDENTITY_CACHE: Dict[str, Tuple[datetime, Dict[str, Any]]] = {}
_TEAM_PROVIDER_IDENTITY_CACHE_TTL = timedelta(hours=12)
_TEAM_DOMESTIC_MEMBERSHIP_CACHE: Dict[str, Tuple[datetime, Optional[Dict[str, Any]]]] = {}
_TEAM_DOMESTIC_MEMBERSHIP_CACHE_TTL = timedelta(hours=6)
_TEAM_IDENTITY_REGISTRY_LOCK = asyncio.Lock()
_TEAM_IDENTITY_CONTEXT_CACHE: Optional[Dict[str, Any]] = None
_TEAM_IDENTITY_CONTEXT_CACHE_AT: Optional[datetime] = None
_TEAM_IDENTITY_CONTEXT_CACHE_TTL = timedelta(minutes=10)
_TEAM_IDENTITY_CONTEXT_CACHE_LOCK = asyncio.Lock()
_INJURY_REPORT_CACHE: Dict[str, Tuple[datetime, List[Dict[str, Any]]]] = {}
_INJURY_REPORT_CACHE_TTL = timedelta(minutes=15)

# The Elo layer is a slow pre-match prior rebuilt from normalized historical results.
# It is intentionally process-cached and never writes to the existing learning tables.
_GLOBAL_ELO_CACHE: Optional[Dict[str, Any]] = None
_GLOBAL_ELO_CACHE_AT: Optional[datetime] = None
_GLOBAL_ELO_CACHE_RETRY_AT: Optional[datetime] = None
_GLOBAL_ELO_DIRTY_AT: Optional[datetime] = None
_GLOBAL_ELO_CACHE_LOCK = asyncio.Lock()
_GLOBAL_ELO_TIMEZONE = ZoneInfo("Europe/Rome")
_GLOBAL_ELO_CACHE_TTL = timedelta(days=1)
_GLOBAL_ELO_REFRESH_DEBOUNCE = timedelta(minutes=5)
# Avoid hammering Supabase on every prediction if a cache rebuild temporarily fails.
_GLOBAL_ELO_CACHE_RETRY_DELAY = timedelta(minutes=5)

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_PRIMARY_MODEL = "gemini-3.8-flash"
GEMINI_FALLBACK_MODEL = "gemini-3.5-flash-lite"

CUP_LEARNING_WEIGHT_INITIAL = 0.45

COMPETITION_PROFILES: Dict[str, Dict[str, Any]] = {
    "eng.1": {"avg_h": 1.54, "avg_a": 1.24, "kind": "LEAGUE", "tail_disp": 0.14, "learn_w": 1.00},
    "esp.1": {"avg_h": 1.44, "avg_a": 1.12, "kind": "LEAGUE", "tail_disp": 0.12, "learn_w": 1.00},
    "ita.1": {"avg_h": 1.39, "avg_a": 1.11, "kind": "LEAGUE", "tail_disp": 0.11, "learn_w": 1.00},
    "ger.1": {"avg_h": 1.66, "avg_a": 1.34, "kind": "LEAGUE", "tail_disp": 0.18, "learn_w": 1.00},
    "fra.1": {"avg_h": 1.45, "avg_a": 1.14, "kind": "LEAGUE", "tail_disp": 0.13, "learn_w": 1.00},
    "uefa.champions": {"avg_h": 1.58, "avg_a": 1.24, "kind": "EURO", "tail_disp": 0.17, "learn_w": 0.90},
    "uefa.europa": {"avg_h": 1.52, "avg_a": 1.18, "kind": "EURO", "tail_disp": 0.16, "learn_w": 0.85},
    "uefa.europa.conf": {"avg_h": 1.54, "avg_a": 1.16, "kind": "EURO", "tail_disp": 0.18, "learn_w": 0.75},
    "eng.fa": {"avg_h": 1.56, "avg_a": 1.24, "kind": "CUP", "tail_disp": 0.20, "learn_w": CUP_LEARNING_WEIGHT_INITIAL},
    "eng.league_cup": {"avg_h": 1.54, "avg_a": 1.22, "kind": "CUP", "tail_disp": 0.20, "learn_w": CUP_LEARNING_WEIGHT_INITIAL},
    "esp.copa_del_rey": {"avg_h": 1.50, "avg_a": 1.18, "kind": "CUP", "tail_disp": 0.18, "learn_w": CUP_LEARNING_WEIGHT_INITIAL},
    "ita.coppa_italia": {"avg_h": 1.44, "avg_a": 1.12, "kind": "CUP", "tail_disp": 0.16, "learn_w": CUP_LEARNING_WEIGHT_INITIAL},
    "ger.dfb_pokal": {"avg_h": 1.72, "avg_a": 1.38, "kind": "CUP", "tail_disp": 0.22, "learn_w": CUP_LEARNING_WEIGHT_INITIAL},
    "fra.coupe_de_france": {"avg_h": 1.52, "avg_a": 1.18, "kind": "CUP", "tail_disp": 0.19, "learn_w": CUP_LEARNING_WEIGHT_INITIAL},
}
DEFAULT_COMP_PROFILE = {"avg_h": 1.48, "avg_a": 1.18, "kind": "LEAGUE", "tail_disp": 0.14, "learn_w": 0.85}


class DataConfidence(str, Enum):
    OBSERVED = "observed"
    ESTIMATED = "estimated"
    MISSING = "missing"
    LOW_CONFIDENCE = "low_confidence"


@dataclass
class PlayerProfile:
    name: str
    pos: str = "MF"
    attack: float = 0.72
    defense: float = 0.72
    creation: float = 0.72
    finishing: float = 0.72
    progression: float = 0.72
    fitness: float = 1.00
    position_fit: float = 1.00
    core_tier: float = 1.00  # >1.05 为核心主力，<0.95 为边缘替补

    def composite_score(self, role_mode: str = "balanced") -> float:
        fit_mult = clamp(0.75 + 0.25 * self.fitness, 0.65, 1.05) * clamp(self.position_fit, 0.82, 1.05)
        if role_mode == "attack":
            raw = 0.34 * self.attack + 0.32 * self.finishing + 0.22 * self.creation + 0.12 * self.progression
        elif role_mode == "creation":
            raw = 0.38 * self.creation + 0.30 * self.progression + 0.20 * self.attack + 0.12 * self.defense
        elif role_mode == "defense":
            raw = 0.52 * self.defense + 0.24 * self.progression + 0.14 * self.creation + 0.10 * self.attack
        elif role_mode == "finishing":
            raw = 0.55 * self.finishing + 0.20 * self.attack + 0.15 * self.creation + 0.10 * self.progression
        elif role_mode == "progression":
            raw = 0.50 * self.progression + 0.30 * self.creation + 0.12 * self.attack + 0.08 * self.defense
        else:
            raw = (
                0.22 * self.attack
                + 0.22 * self.defense
                + 0.20 * self.creation
                + 0.18 * self.finishing
                + 0.18 * self.progression
            )
        return clamp(raw * fit_mult * self.core_tier, 0.35, 1.45)


@dataclass
class LineupStrengthReport:
    strength_index: float = 1.0
    delta_from_baseline: float = 0.0
    attack_index: float = 1.0
    creation_index: float = 1.0
    finishing_index: float = 1.0
    defense_index: float = 1.0
    progression_index: float = 1.0
    # Cross-team player-quality evidence is separate from the relative-to-own-XI
    # rotation indices above. It is neutral when player-level evidence is absent.
    absolute_attack_index: float = 1.0
    absolute_defense_index: float = 1.0
    absolute_attack_confidence: float = 0.0
    absolute_defense_confidence: float = 0.0
    absolute_attack_players: int = 0
    absolute_defense_players: int = 0
    bench_strength_index: float = 1.0
    bench_attack_index: float = 1.0
    bench_defense_index: float = 1.0
    starter_count: int = 0
    bench_count: int = 0
    rotation_count: int = 0
    avg_fitness: float = 1.0
    key_starters_in_count: int = 0
    confidence: str = DataConfidence.ESTIMATED.value
    note: str = ""


@dataclass
class ControlQualityReport:
    defense_pressure_d: float = 0.0   # D_t: 防守承压程度 [-1, 1]
    counter_threat_c: float = 0.0     # C_t: 反击威胁程度 [0, 1]
    opp_chance_quality_q: float = 0.0 # Q_t: 对手机会质量 [0, 1]
    spd: float = 0.0                  # Score–Performance Divergence
    is_fragile_lead: bool = False
    confidence: str = DataConfidence.ESTIMATED.value


@dataclass
class MatchStateVector:
    score_state: str = "EVEN"          # LEADING_1 / LEADING_2PLUS / TRAILING_1 / TRAILING_2PLUS / EVEN
    dominance: str = "BALANCED"        # DOMINANT_HOME / DOMINANT_AWAY / BALANCED
    lineup_strength: str = "STEADY"    # RECOVERING / DEPLETED / STEADY
    tempo: str = "NORMAL"              # HIGH / NORMAL / SLOWED
    defensive_block: str = "MID_BLOCK" # HIGH_PRESS / MID_BLOCK / LOW_BLOCK
    fatigue: str = "FRESH"             # FRESH / MODERATE / TIRED / CRITICAL
    red_card_state: str = "NONE"       # NONE / SELF_DOWN / OPP_DOWN / BOTH_DOWN
    tags: List[str] = field(default_factory=list)
    d_pressure: float = 0.0
    c_counter: float = 0.0
    q_quality: float = 0.0
    spd: float = 0.0


def get_comp_profile(league_slug: str = "", league_cn: str = "") -> Dict[str, Any]:
    slug = (league_slug or "").strip()
    if not slug or slug == "db_fallback":
        slug = LEAGUE_CN_TO_SLUG.get((league_cn or "").strip(), "")
    prof = dict(COMPETITION_PROFILES.get(slug) or DEFAULT_COMP_PROFILE)
    if any(k in (league_cn or "") for k in ("杯", "Cup", "Pokal", "Copa", "Coppa", "Coupe")):
        prof["kind"] = "CUP"
        prof["learn_w"] = min(float(prof["learn_w"]), CUP_LEARNING_WEIGHT_INITIAL)
    elif any(k in (league_cn or "") for k in ("欧冠", "欧联", "欧协")):
        prof["kind"] = "EURO"
    return prof


def supa_headers() -> Dict[str, str]:
    return {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "return=representation",
    }


async def _fetch_team_row_by_id(
    client: httpx.AsyncClient, team_id: str
) -> Optional[Dict[str, Any]]:
    response = await client.get(
        f"{SUPABASE_URL}/rest/v1/teams",
        params={"select": "team_id,canonical_name,identity_status",
                "team_id": f"eq.{team_id}", "limit": "1"},
        headers=supa_headers(),
    )
    response.raise_for_status()
    rows = response.json() if response.content else []
    return rows[0] if isinstance(rows, list) and len(rows) == 1 else None


async def _get_or_create_team_entity(
    client: httpx.AsyncClient,
    canonical_name: str,
    identity_status: str,
    identity_context: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    if not canonical_name:
        return None

    context = identity_context if isinstance(identity_context, dict) else {}
    key = normalize_team_name(canonical_name)
    team_by_name = context.get("_team_rows_by_name")
    if isinstance(team_by_name, dict):
        cached = team_by_name.get(key)
        if isinstance(cached, dict):
            return dict(cached)

    # A complete, preloaded team snapshot lets the first schedule pass avoid
    # one Supabase SELECT per club. If unavailable/truncated, read before insert.
    if not context.get("_team_snapshot_complete"):
        response = await client.get(
            f"{SUPABASE_URL}/rest/v1/teams",
            params={"select": "team_id,canonical_name,identity_status",
                    "canonical_name": f"eq.{canonical_name}", "limit": "2"},
            headers=supa_headers(),
        )
        response.raise_for_status()
        rows = response.json() if response.content else []
        if isinstance(rows, list) and len(rows) == 1:
            if isinstance(team_by_name, dict):
                team_by_name[key] = dict(rows[0])
            return rows[0]
        if isinstance(rows, list) and len(rows) > 1:
            return None

    created_now = False
    create_response = await client.post(
        f"{SUPABASE_URL}/rest/v1/teams",
        headers={
            **supa_headers(),
            "Prefer": "resolution=ignore-duplicates,return=representation",
        },
        json={"canonical_name": canonical_name, "identity_status": identity_status},
    )
    if create_response.status_code not in (200, 201):
        if create_response.status_code not in (409, 422):
            create_response.raise_for_status()
    created = create_response.json() if create_response.content else []
    if isinstance(created, list) and len(created) == 1:
        row = dict(created[0])
        created_now = True
    else:
        # A concurrent worker may have won the unique-name insert. Read the
        # canonical row back and only reuse it after the database confirms it.
        verify_response = await client.get(
            f"{SUPABASE_URL}/rest/v1/teams",
            params={"select": "team_id,canonical_name,identity_status",
                    "canonical_name": f"eq.{canonical_name}", "limit": "2"},
            headers=supa_headers(),
        )
        verify_response.raise_for_status()
        verified = verify_response.json() if verify_response.content else []
        if not isinstance(verified, list) or len(verified) != 1:
            return None
        row = dict(verified[0])

    if isinstance(team_by_name, dict):
        team_by_name[key] = row
    team_by_id = context.get("_team_rows_by_id")
    if isinstance(team_by_id, dict) and row.get("team_id"):
        team_by_id[str(row["team_id"])] = row
    # Signal only this invocation; never store the flag in shared cache.
    return {**row, "_created_now": created_now}


async def _get_provider_team_mapping(
    client: httpx.AsyncClient, namespace: str, external_id: str
) -> List[Dict[str, Any]]:
    response = await client.get(
        f"{SUPABASE_URL}/rest/v1/provider_team_identities",
        params={
            "select": "team_id,observed_name,identity_method",
            "provider": "eq.espn",
            "namespace": f"eq.{namespace}",
            "provider_team_id": f"eq.{external_id}",
            "limit": "2",
        },
        headers=supa_headers(),
    )
    response.raise_for_status()
    rows = response.json() if response.content else []
    return rows if isinstance(rows, list) else []


async def _load_team_identity_context(
    client: httpx.AsyncClient,
) -> Dict[str, Any]:
    """Load a bounded, cached identity crosswalk for the lightweight tick.

    The cache is separate from the prediction dataset. It lets the scheduler
    discover new clubs without loading match snapshots, feature archives, or ML.
    """
    global _TEAM_IDENTITY_CONTEXT_CACHE, _TEAM_IDENTITY_CONTEXT_CACHE_AT
    now = datetime.now(timezone.utc)
    if (
        _TEAM_IDENTITY_CONTEXT_CACHE is not None
        and _TEAM_IDENTITY_CONTEXT_CACHE_AT is not None
        and now - _TEAM_IDENTITY_CONTEXT_CACHE_AT < _TEAM_IDENTITY_CONTEXT_CACHE_TTL
    ):
        return _TEAM_IDENTITY_CONTEXT_CACHE

    async with _TEAM_IDENTITY_CONTEXT_CACHE_LOCK:
        now = datetime.now(timezone.utc)
        if (
            _TEAM_IDENTITY_CONTEXT_CACHE is not None
            and _TEAM_IDENTITY_CONTEXT_CACHE_AT is not None
            and now - _TEAM_IDENTITY_CONTEXT_CACHE_AT < _TEAM_IDENTITY_CONTEXT_CACHE_TTL
        ):
            return _TEAM_IDENTITY_CONTEXT_CACHE

        try:
            teams_resp, aliases_resp, provider_resp = await asyncio.gather(
                client.get(
                    f"{SUPABASE_URL}/rest/v1/teams",
                    params={
                        "select": "team_id,canonical_name,identity_status",
                        "order": "canonical_name.asc",
                        "limit": "2000",
                    },
                    headers=supa_headers(),
                ),
                client.get(
                    f"{SUPABASE_URL}/rest/v1/team_aliases",
                    params={
                        "select": "team_id,alias,normalized_alias",
                        "limit": "10000",
                    },
                    headers=supa_headers(),
                ),
                client.get(
                    f"{SUPABASE_URL}/rest/v1/provider_team_identities",
                    params={
                        "select": "provider,namespace,provider_team_id,team_id,observed_name,identity_method",
                        "provider": "eq.espn",
                        "limit": "10000",
                    },
                    headers=supa_headers(),
                ),
            )
            teams_resp.raise_for_status()
            aliases_resp.raise_for_status()
            provider_resp.raise_for_status()
            team_rows = teams_resp.json() if teams_resp.content else []
            alias_rows = aliases_resp.json() if aliases_resp.content else []
            provider_rows = provider_resp.json() if provider_resp.content else []
            if not all(isinstance(rows, list) for rows in (team_rows, alias_rows, provider_rows)):
                raise ValueError("Team identity registry returned a non-list response")

            team_by_id = {
                str(row.get("team_id")): dict(row)
                for row in team_rows
                if row.get("team_id") and row.get("canonical_name")
            }
            team_by_name = {
                normalize_team_name(row.get("canonical_name")): dict(row)
                for row in team_rows
                if row.get("team_id") and row.get("canonical_name")
                and normalize_team_name(row.get("canonical_name"))
            }
            alias_map = build_team_alias_map(team_rows, alias_rows)
            provider_by_key: Dict[str, Dict[str, Any]] = {}
            for row in provider_rows:
                key = provider_identity_cache_key(
                    row.get("provider"), row.get("namespace"), row.get("provider_team_id")
                )
                team_row = team_by_id.get(str(row.get("team_id") or ""))
                if not key or not team_row:
                    continue
                mapping = {
                    "team_id": str(row.get("team_id")),
                    "observed_name": str(row.get("observed_name") or ""),
                    "identity_method": str(row.get("identity_method") or "provider_id_confirmed"),
                    "canonical_name": str(team_row.get("canonical_name") or "").strip(),
                }
                provider_by_key[key] = mapping
                _TEAM_PROVIDER_IDENTITY_CACHE[key] = (
                    now + _TEAM_PROVIDER_IDENTITY_CACHE_TTL, dict(mapping)
                )

            context = {
                "_team_aliases": alias_map,
                "_team_rows_by_id": team_by_id,
                "_team_rows_by_name": team_by_name,
                "_provider_identity_by_key": provider_by_key,
                # Exact-cap hits may mean a truncated result; only a clearly
                # complete snapshot may safely skip a missing-key lookup.
                "_team_snapshot_complete": len(team_rows) < 2000,
                "_provider_identity_snapshot_complete": len(provider_rows) < 10000,
            }
            _TEAM_IDENTITY_CONTEXT_CACHE = context
            _TEAM_IDENTITY_CONTEXT_CACHE_AT = now
            return context
        except Exception as exc:
            print("DFIS_TEAM_IDENTITY_CONTEXT_LOAD_FAILED", {
                "error": f"{type(exc).__name__}: {str(exc)[:180]}",
            }, flush=True)
            return _TEAM_IDENTITY_CONTEXT_CACHE or {
                "_team_aliases": {},
                "_team_rows_by_id": {},
                "_team_rows_by_name": {},
                "_provider_identity_by_key": {},
                "_team_snapshot_complete": False,
                "_provider_identity_snapshot_complete": False,
            }


async def _resolve_espn_team_identity(
    client: httpx.AsyncClient,
    namespace: str,
    team_payload: Dict[str, Any],
    ratings_map: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    team_payload = team_payload if isinstance(team_payload, dict) else {}
    raw_name = str(team_payload.get("displayName") or team_payload.get("name") or "").strip()
    external_id = str(team_payload.get("id") or "").strip()
    if not raw_name or raw_name in {"主队", "客队", "Unknown"} or not external_id:
        return None

    cache_key = provider_identity_cache_key("espn", namespace, external_id)
    if not cache_key:
        return None
    now = datetime.now(timezone.utc)
    context = ratings_map if isinstance(ratings_map, dict) else {}
    team_created_now = False
    alias_map = context.get("_team_aliases") or {}
    cached = _TEAM_PROVIDER_IDENTITY_CACHE.get(cache_key)
    if cached and cached[0] > now:
        record = dict(cached[1])
        if (
            record.get("team_id")
            and not record.get("identity_conflict")
            and not observed_name_matches_identity(
                raw_name, record.get("canonical_name"), alias_map
            )
        ):
            record = {"identity_conflict": True, "canonical_name": raw_name}
            print("DFIS_TEAM_IDENTITY_CACHE_CONFLICT", {
                "namespace": namespace, "provider_team_id": external_id,
                "observed_name": raw_name,
            }, flush=True)
    else:
        provider_map = context.get("_provider_identity_by_key")
        known_mapping = provider_map.get(cache_key) if isinstance(provider_map, dict) else None
        if known_mapping:
            mapping_rows = [{
                "team_id": known_mapping.get("team_id"),
                "observed_name": known_mapping.get("observed_name"),
                "identity_method": known_mapping.get("identity_method"),
            }]
        elif context.get("_provider_identity_snapshot_complete"):
            mapping_rows = []
        else:
            mapping_rows = await _get_provider_team_mapping(client, namespace, external_id)

        if len(mapping_rows) > 1:
            record = {"identity_conflict": True, "canonical_name": raw_name}
            print("DFIS_TEAM_IDENTITY_AMBIGUOUS", {
                "namespace": namespace, "provider_team_id": external_id,
                "observed_name": raw_name,
            }, flush=True)
        elif mapping_rows:
            mapped_team_id = str(mapping_rows[0].get("team_id") or "")
            team_by_id = context.get("_team_rows_by_id")
            team_row = (
                team_by_id.get(mapped_team_id)
                if isinstance(team_by_id, dict) else None
            )
            if team_row is None and mapped_team_id:
                team_row = await _fetch_team_row_by_id(client, mapped_team_id)
                if team_row and isinstance(team_by_id, dict):
                    team_by_id[mapped_team_id] = dict(team_row)
            canonical = str((team_row or {}).get("canonical_name") or "").strip()
            if not canonical or not observed_name_matches_identity(raw_name, canonical, alias_map):
                record = {"identity_conflict": True, "canonical_name": raw_name}
                print("DFIS_TEAM_IDENTITY_CONFLICT", {
                    "namespace": namespace, "provider_team_id": external_id,
                    "mapped_name": canonical, "observed_name": raw_name,
                }, flush=True)
            else:
                record = {
                    "team_id": mapped_team_id,
                    "canonical_name": canonical,
                    "identity_method": "provider_id_confirmed",
                }
        else:
            canonical = canonical_team_name(raw_name, alias_map)
            is_reviewed_alias = normalize_team_name(raw_name) != normalize_team_name(canonical)
            team_row = await _get_or_create_team_entity(
                client,
                canonical,
                "verified" if is_reviewed_alias else "provisional",
                identity_context=context,
            )
            if not team_row:
                return None
            team_created_now = bool(team_row.pop("_created_now", False))
            mapped_team_id = str(team_row.get("team_id") or "")
            if not mapped_team_id:
                return None
            method = (
                "verified_alias" if is_reviewed_alias
                else ("canonical_existing" if team_row.get("identity_status") == "verified"
                      else "provisional_name")
            )
            insert_response = await client.post(
                f"{SUPABASE_URL}/rest/v1/provider_team_identities",
                params={"on_conflict": "provider,namespace,provider_team_id"},
                headers={
                    **supa_headers(),
                    "Prefer": "resolution=ignore-duplicates,return=representation",
                },
                json={
                    "provider": "espn",
                    "namespace": namespace,
                    "provider_team_id": external_id,
                    "team_id": mapped_team_id,
                    "observed_name": raw_name,
                    "identity_method": method,
                    "last_seen_at": now.isoformat(),
                },
            )
            inserted = insert_response.json() if insert_response.content else []
            if insert_response.status_code in (200, 201) and isinstance(inserted, list) and len(inserted) == 1:
                actual_team_id = str(inserted[0].get("team_id") or "")
                if actual_team_id == mapped_team_id:
                    record = {
                        "team_id": mapped_team_id,
                        "canonical_name": canonical,
                        "identity_method": method,
                    }
                else:
                    record = {"identity_conflict": True, "canonical_name": raw_name}
            else:
                if insert_response.status_code not in (200, 201, 409, 422):
                    insert_response.raise_for_status()
                # Ignore-duplicate may return an empty representation when
                # another worker inserted first. Resolve the winner and verify
                # its canonical name before accepting the provider identity.
                mapping_after_race = await _get_provider_team_mapping(
                    client, namespace, external_id
                )
                if len(mapping_after_race) == 1:
                    raced_id = str(mapping_after_race[0].get("team_id") or "")
                    team_by_id = context.get("_team_rows_by_id")
                    raced_team = (
                        team_by_id.get(raced_id)
                        if isinstance(team_by_id, dict) else None
                    )
                    if raced_team is None:
                        raced_team = await _fetch_team_row_by_id(client, raced_id) if raced_id else None
                    raced_name = str((raced_team or {}).get("canonical_name") or "")
                    if raced_team and raced_name and observed_name_matches_identity(
                        raw_name, raced_name, alias_map
                    ):
                        record = {
                            "team_id": raced_id,
                            "canonical_name": raced_name,
                            "identity_method": "provider_id_confirmed",
                        }
                    else:
                        record = {"identity_conflict": True, "canonical_name": raw_name}
                else:
                    insert_response.raise_for_status()
                    return None

        _TEAM_PROVIDER_IDENTITY_CACHE[cache_key] = (
            now + (_TEAM_PROVIDER_IDENTITY_CACHE_TTL if not record.get("identity_conflict")
                   else timedelta(minutes=10)),
            dict(record),
        )

    canonical = str(record.get("canonical_name") or "")
    if canonical and record.get("team_id") and not record.get("identity_conflict"):
        alias_target = context.get("_team_aliases")
        if isinstance(alias_target, dict):
            alias_key = normalize_team_name(raw_name)
            if alias_key and alias_key != normalize_team_name(canonical):
                alias_target[alias_key] = canonical
        provider_map = context.get("_provider_identity_by_key")
        if isinstance(provider_map, dict):
            provider_map[cache_key] = {
                "team_id": str(record["team_id"]),
                "observed_name": raw_name,
                "identity_method": str(record.get("identity_method") or ""),
                "canonical_name": canonical,
            }
    if team_created_now and not record.get("identity_conflict"):
        # Newly discovered fixture clubs must enter the Elo universe without
        # waiting for a finished match or the next nightly full refresh.
        global _GLOBAL_ELO_DIRTY_AT
        if _GLOBAL_ELO_DIRTY_AT is None:
            _GLOBAL_ELO_DIRTY_AT = datetime.now(timezone.utc)
        print("DFIS_ELO_NEW_TEAM_REGISTERED", {
            "namespace": namespace,
            "provider_team_id": external_id,
            "team_id": record.get("team_id"),
            "team": canonical,
        }, flush=True)
    return record


async def _upsert_team_season_membership(
    client: httpx.AsyncClient,
    team_id: str,
    namespace: str,
    source_date: Any,
    source: str,
) -> Optional[Dict[str, Any]]:
    if not team_id or not is_domestic_tier_slug(namespace):
        return None
    try:
        season, season_start, season_end = football_season_window(source_date)
    except (TypeError, ValueError):
        return None

    cache_key = f"{team_id}|{season}"
    now = datetime.now(timezone.utc)
    cached = _TEAM_DOMESTIC_MEMBERSHIP_CACHE.get(cache_key)
    tier_key = elo_league_for_schedule_slug(namespace) or namespace
    if (cached and cached[0] > now and cached[1]
            and cached[1].get("namespace") == namespace
            and cached[1].get("tier_key") == tier_key):
        return dict(cached[1])

    payload = {
        "team_id": team_id,
        "provider": "espn",
        "namespace": namespace,
        "season": season,
        "tier_key": tier_key,
        "source": str(source or "espn_schedule"),
        "valid_from": season_start.isoformat(),
        "valid_to": season_end.isoformat(),
        "observed_at": now.isoformat(),
    }
    response = await client.post(
        f"{SUPABASE_URL}/rest/v1/team_season_memberships",
        params={"on_conflict": "team_id,provider,namespace,season"},
        headers={
            **supa_headers(),
            "Prefer": "resolution=merge-duplicates,return=representation",
        },
        json=payload,
    )
    if response.status_code not in (200, 201):
        print("DFIS_TEAM_MEMBERSHIP_WRITE_FAILED", {
            "team_id": team_id, "namespace": namespace,
            "season": season, "status": response.status_code,
        })
        return None
    record = {
        "namespace": namespace,
        "tier_key": tier_key,
        "observed_at": now.isoformat(),
        "season": season,
    }
    _TEAM_DOMESTIC_MEMBERSHIP_CACHE[cache_key] = (
        now + _TEAM_DOMESTIC_MEMBERSHIP_CACHE_TTL, record
    )
    return record


async def _get_team_season_membership(
    client: httpx.AsyncClient,
    team_id: str,
    target_date: Any,
) -> Optional[Dict[str, Any]]:
    if not team_id:
        return None
    try:
        season, _, _ = football_season_window(target_date)
    except (TypeError, ValueError):
        return None
    cache_key = f"{team_id}|{season}"
    now = datetime.now(timezone.utc)
    cached = _TEAM_DOMESTIC_MEMBERSHIP_CACHE.get(cache_key)
    if cached and cached[0] > now:
        return dict(cached[1]) if cached[1] else None

    response = await client.get(
        f"{SUPABASE_URL}/rest/v1/team_season_memberships",
        params={
            "select": "namespace,tier_key,season,observed_at",
            "team_id": f"eq.{team_id}",
            "season": f"eq.{season}",
            "order": "observed_at.desc",
            "limit": "1",
        },
        headers=supa_headers(),
    )
    if response.status_code != 200:
        return None
    rows = response.json() if response.content else []
    record = rows[0] if isinstance(rows, list) and rows else None
    _TEAM_DOMESTIC_MEMBERSHIP_CACHE[cache_key] = (
        now + _TEAM_DOMESTIC_MEMBERSHIP_CACHE_TTL,
        dict(record) if record else None,
    )
    return dict(record) if record else None


def _extract_espn_logo_url(payload: Any, fallback_provider_id: str = "") -> str:
    """Return a verified HTTPS ESPN image URL from a provider payload."""
    candidates = []
    if isinstance(payload, dict):
        for key in ("logo", "logos", "images"):
            value = payload.get(key)
            if isinstance(value, str):
                candidates.append(value)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, str):
                        candidates.append(item)
                    elif isinstance(item, dict):
                        candidates.extend([item.get("href"), item.get("url")])
            elif isinstance(value, dict):
                candidates.extend([
                    value.get("href"), value.get("url"),
                    value.get("light"), value.get("dark"),
                ])
    for candidate in candidates:
        url = str(candidate or "").strip()
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme == "https" and (
            host == "espncdn.com" or host.endswith(".espncdn.com")
        ):
            return url

    # ESPN scoreboard competitors sometimes omit inline logo metadata.
    # Their provider team ID is still an exact identity key, not a name guess.
    provider_id = str(fallback_provider_id or "").strip()
    if provider_id.isdigit():
        return f"https://a.espncdn.com/i/teamlogos/soccer/500/{provider_id}.png"
    return ""


async def _persist_football_logo_asset(
    client: httpx.AsyncClient,
    asset_key: str,
    source_payload: Any,
    fallback_provider_id: str = "",
) -> str:
    """Download a provider crest once and persist it in public Supabase Storage."""
    source_url = _extract_espn_logo_url(source_payload, fallback_provider_id)
    now = datetime.now(timezone.utc)
    cached = _FOOTBALL_LOGO_CACHE.get(asset_key)
    if cached and cached[0] > now:
        return cached[1]
    if not source_url:
        _FOOTBALL_LOGO_CACHE[asset_key] = (now + timedelta(days=7), "")
        return ""
    if not SUPABASE_URL or not SUPABASE_KEY or not asset_key:
        return ""

    try:
        lookup = await client.get(
            f"{SUPABASE_URL}/rest/v1/football_assets",
            params={"select": "public_url", "asset_key": f"eq.{asset_key}", "limit": "1"},
            headers=supa_headers(),
        )
        if lookup.status_code == 200:
            rows = lookup.json() if lookup.content else []
            if isinstance(rows, list) and rows and rows[0].get("public_url"):
                public_url = str(rows[0]["public_url"])
                _FOOTBALL_LOGO_CACHE[asset_key] = (now + _FOOTBALL_LOGO_CACHE_TTL, public_url)
                return public_url

        image_response = await client.get(source_url, timeout=12.0, follow_redirects=True)
        if image_response.status_code == 404:
            # Some lower-tier clubs have no ESPN CDN crest; avoid retrying each scheduler tick.
            _FOOTBALL_LOGO_CACHE[asset_key] = (now + timedelta(days=7), "")
            return ""
        image_response.raise_for_status()
        content_type = str(image_response.headers.get("content-type") or "").split(";")[0].lower()
        extensions = {
            "image/png": "png",
            "image/jpeg": "jpg",
            "image/webp": "webp",
        }
        extension = extensions.get(content_type)
        image_bytes = image_response.content
        if not extension or not image_bytes or len(image_bytes) > 2 * 1024 * 1024:
            _FOOTBALL_LOGO_CACHE[asset_key] = (now + timedelta(days=7), "")
            return ""

        safe_key = re.sub(r"[^a-zA-Z0-9_-]+", "_", asset_key).strip("_")
        storage_path = f"{safe_key}.{extension}"
        upload = await client.post(
            f"{SUPABASE_URL}/storage/v1/object/{_FOOTBALL_LOGO_BUCKET}/{storage_path}",
            content=image_bytes,
            headers={
                "apikey": SUPABASE_KEY,
                "Authorization": f"Bearer {SUPABASE_KEY}",
                "Content-Type": content_type,
                "x-upsert": "true",
            },
            timeout=20.0,
        )
        if upload.status_code not in (200, 201):
            upload.raise_for_status()

        public_url = f"{SUPABASE_URL}/storage/v1/object/public/{_FOOTBALL_LOGO_BUCKET}/{storage_path}"
        asset_type = "team" if asset_key.startswith("team:") else "competition"
        saved = await client.post(
            f"{SUPABASE_URL}/rest/v1/football_assets?on_conflict=asset_key",
            headers={
                **supa_headers(),
                "Prefer": "resolution=merge-duplicates,return=minimal",
            },
            json={
                "asset_key": asset_key,
                "asset_type": asset_type,
                "source_provider": "espn",
                "source_url": source_url,
                "storage_path": storage_path,
                "public_url": public_url,
                "updated_at": now.isoformat(),
            },
        )
        saved.raise_for_status()
        _FOOTBALL_LOGO_CACHE[asset_key] = (now + _FOOTBALL_LOGO_CACHE_TTL, public_url)
        return public_url
    except Exception as exc:
        # Asset failures must never block fixture sync, prediction or learning.
        print("DFIS_LOGO_ASSET_BEST_EFFORT_ERROR", {
            "asset_key": asset_key,
            "error": f"{type(exc).__name__}: {str(exc)[:160]}",
        }, flush=True)
        return ""


async def _ensure_espn_team_lifecycle(
    client: httpx.AsyncClient,
    namespace: str,
    home_team_payload: Dict[str, Any],
    away_team_payload: Dict[str, Any],
    kickoff_at: Any,
    ratings_map: Optional[Dict[str, Any]] = None,
) -> Dict[str, Optional[Dict[str, Any]]]:
    """Resolve both fixture clubs and attach current-season domestic evidence.

    This registry is best-effort: a metadata failure never blocks the fixture,
    prediction, or existing post-match learning pipeline.
    """
    empty = {"home": None, "away": None}
    if not SUPABASE_URL or not SUPABASE_KEY:
        return empty
    try:
        async with _TEAM_IDENTITY_REGISTRY_LOCK:
            home = await _resolve_espn_team_identity(
                client, namespace, home_team_payload, ratings_map
            )
            away = await _resolve_espn_team_identity(
                client, namespace, away_team_payload, ratings_map
            )
            for record, team_payload in ((home, home_team_payload), (away, away_team_payload)):
                if not record or record.get("identity_conflict"):
                    continue
                team_id = str(record.get("team_id") or "")
                if not team_id:
                    continue
                logo_url = await _persist_football_logo_asset(
                    client,
                    f"team:{team_id}",
                    team_payload,
                    fallback_provider_id=str(team_payload.get("id") or ""),
                )
                if logo_url:
                    record["logo_url"] = logo_url
                if is_domestic_tier_slug(namespace):
                    membership = await _upsert_team_season_membership(
                        client, team_id, namespace, kickoff_at,
                        source="espn_scoreboard_fixture",
                    )
                else:
                    membership = await _get_team_season_membership(
                        client, team_id, kickoff_at
                    )
                if membership:
                    record["membership"] = membership
            return {"home": home, "away": away}
    except Exception as exc:
        print("DFIS_TEAM_LIFECYCLE_BEST_EFFORT_ERROR", {
            "namespace": namespace, "error": f"{type(exc).__name__}: {str(exc)[:180]}",
        })
        return empty


async def _persist_domestic_membership_from_form(
    client: httpx.AsyncClient,
    identity: Optional[Dict[str, Any]],
    form_result: Dict[str, Any],
) -> None:
    if not identity or identity.get("identity_conflict"):
        return
    source = str(form_result.get("latest_domestic_assignment_source") or "")
    if source not in {
        "actual_scheduled_domestic_fixture",
        "actual_completed_domestic_fixture",
        "stored_domestic_fixture",
    }:
        return
    namespace = str(form_result.get("latest_domestic_league_slug") or "")
    if not is_domestic_tier_slug(namespace):
        return
    try:
        await _upsert_team_season_membership(
            client,
            str(identity.get("team_id") or ""),
            namespace,
            form_result.get("latest_domestic_match_date"),
            source=f"espn_team_schedule:{source}",
        )
    except Exception as exc:
        print("DFIS_TEAM_MEMBERSHIP_FORM_SYNC_FAILED", {
            "team_id": identity.get("team_id"),
            "namespace": namespace,
            "error": f"{type(exc).__name__}: {str(exc)[:180]}",
        })


async def sync_finished_match_to_canonical_table(
    client: httpx.AsyncClient,
    match_row: Dict[str, Any],
) -> Dict[str, Any]:
    """Mirror a verified ESPN full-time result into the normalized matches table.

    This is deliberately separate from team/player learning: a mirror failure
    must never block either learning pipeline or change its idempotency state.
    """
    legacy_id = str(match_row.get("match_id") or "")
    provider_match_id = legacy_id[len("espn_"):] if legacy_id.startswith("espn_") else legacy_id
    if not provider_match_id:
        return {"status": "unmapped", "reason": "missing_provider_match_id"}

    try:
        source_resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/match_sources",
            params={
                "select": "match_id",
                "provider": "eq.espn",
                "provider_match_id": f"eq.{provider_match_id}",
                "limit": "2",
            },
            headers=supa_headers(),
        )
        source_resp.raise_for_status()
        source_rows = source_resp.json()
        if len(source_rows) != 1:
            return {
                "status": "unmapped" if not source_rows else "ambiguous",
                "provider_match_id": provider_match_id,
            }

        canonical_id = str(source_rows[0].get("match_id") or "")
        if not canonical_id:
            return {"status": "unmapped", "provider_match_id": provider_match_id}

        patch_body: Dict[str, Any] = {"status": "finished"}
        for field in ("home_score", "away_score"):
            value = match_row.get(field)
            if value is not None:
                patch_body[field] = int(value)

        # Detect a genuinely new/changed final result before writing. The tick
        # revisits finished fixtures, so an unconditional dirty mark would keep
        # resetting the debounce and prevent Elo from ever rebuilding.
        current_resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/matches",
            params={
                "select": "match_id,status,home_score,away_score",
                "match_id": f"eq.{canonical_id}",
                "limit": "1",
            },
            headers=supa_headers(),
        )
        current_resp.raise_for_status()
        current_rows = current_resp.json()
        current_row = current_rows[0] if current_rows else {}
        changed_result = (
            str(current_row.get("status") or "").casefold() != "finished"
            or any(
                patch_body.get(field) is not None
                and current_row.get(field) != patch_body.get(field)
                for field in ("home_score", "away_score")
            )
        )

        match_resp = await client.patch(
            f"{SUPABASE_URL}/rest/v1/matches",
            params={"match_id": f"eq.{canonical_id}"},
            headers=supa_headers(),
            json=patch_body,
        )
        match_resp.raise_for_status()
        updated_rows = match_resp.json() if match_resp.content else []
        if not updated_rows:
            return {
                "status": "not_found",
                "canonical_match_id": canonical_id,
                "provider_match_id": provider_match_id,
            }
        if changed_result:
            global _GLOBAL_ELO_DIRTY_AT
            _GLOBAL_ELO_DIRTY_AT = datetime.now(timezone.utc)
        return {
            "status": "synced",
            "canonical_match_id": canonical_id,
            "provider_match_id": provider_match_id,
            "home_score": patch_body.get("home_score"),
            "away_score": patch_body.get("away_score"),
            "elo_result_changed": changed_result,
        }
    except Exception as exc:
        # Keep canonical mirroring best-effort so team and player learning
        # continue even if the secondary normalized table is temporarily down.
        return {
            "status": "error",
            "provider_match_id": provider_match_id,
            "error": f"{type(exc).__name__}: {str(exc)[:240]}",
        }


def clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, float(val)))


def _parse_iso_utc(dt_str: str, fallback: Optional[datetime] = None) -> datetime:
    try:
        dt = datetime.fromisoformat(str(dt_str).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return fallback or datetime.now(timezone.utc)


def _negbin_pmf(k: int, lam: float, r: float) -> float:
    lam = max(0.0005, float(lam))
    r = clamp(float(r), 0.60, 30.0)
    k = max(0, int(k))

    log_p = (
        math.lgamma(k + r)
        - math.lgamma(r)
        - math.lgamma(k + 1)
        + r * math.log(r / (r + lam))
        + k * math.log(lam / (r + lam))
    )
    return max(0.0, math.exp(clamp(log_p, -60.0, 0.0)))


def dc_tau(x: int, y: int, lam_h: float, lam_a: float, rho: float = -0.10) -> float:
    if x == 0 and y == 0:
        return max(0.1, 1.0 - lam_h * lam_a * rho)
    if x == 0 and y == 1:
        return max(0.1, 1.0 + lam_h * rho)
    if x == 1 and y == 0:
        return max(0.1, 1.0 + lam_a * rho)
    if x == 1 and y == 1:
        return max(0.1, 1.0 - rho)
    return 1.0


def compute_dispersion_r(
    lam_self_rem: float,
    lam_opp_rem: float,
    base_disp: float = 0.14,
    openness_score: float = 0.50,
    uncertainty_score: float = 0.35,
    calibrated_phi: Optional[float] = None,
    calibrated_weight: Optional[float] = None,
) -> float:
    self_xg = max(0.15, float(lam_self_rem))
    opp_xg = max(0.15, float(lam_opp_rem))
    open_c = clamp(openness_score, 0.0, 1.0)
    unc_c = clamp(uncertainty_score, 0.0, 1.0)

    pace_pull = clamp((self_xg + 0.5 * opp_xg - 2.3) * 0.08, -0.10, 0.16)
    open_pull = (open_c - 0.50) * 0.34
    unc_pull = (unc_c - 0.35) * 0.22
    comp_pull = clamp((float(base_disp) - 0.12) * 0.90, -0.04, 0.18)

    heuristic_phi = clamp(0.06 + comp_pull + pace_pull + open_pull + unc_pull, 0.03, 0.95)
    # When enough archived pre-match forecasts exist, blend empirical residual
    # dispersion with the transparent heuristic. Sparse samples remain conservative.
    if calibrated_phi is not None:
        empirical_phi = clamp(float(calibrated_phi), 0.03, 0.95)
        # Reliability grows smoothly with archived sample count and is capped.
        empirical_weight = clamp(float(calibrated_weight or 0.0), 0.0, 0.65)
        overdispersion_phi = (1.0 - empirical_weight) * heuristic_phi + empirical_weight * empirical_phi
    else:
        overdispersion_phi = heuristic_phi
    return round(clamp(1.0 / overdispersion_phi, 1.05, 25.0), 4)


def derive_match_process_features(box_stats: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Transparent box-score proxies. Missing values stay missing, never fake zero."""
    st = box_stats or {}

    def val(key: str) -> Optional[float]:
        raw = st.get(key)
        try:
            return float(raw) if raw is not None else None
        except (TypeError, ValueError):
            return None

    sh, sa = val("shots_h"), val("shots_a")
    th, ta = val("sot_h"), val("sot_a")
    ph, pa = val("poss_h"), val("poss_a")
    total_shots = sh + sa if sh is not None and sa is not None else None
    total_sot = th + ta if th is not None and ta is not None else None
    shot_accuracy = total_sot / total_shots if total_shots is not None and total_shots > 0 else None
    return {
        "shots_total": total_shots,
        "shots_on_target_total": total_sot,
        "shot_accuracy_h": round(th / sh, 4) if th is not None and sh is not None and sh > 0 else None,
        "shot_accuracy_a": round(ta / sa, 4) if ta is not None and sa is not None and sa > 0 else None,
        "shot_accuracy_total": round(shot_accuracy, 4) if shot_accuracy is not None else None,
        "possession_share_h": round(ph / 100.0, 4) if ph is not None else None,
        "possession_share_a": round(pa / 100.0, 4) if pa is not None else None,
        "corners_total": (
            float(st["corners_h"]) + float(st["corners_a"])
            if st.get("corners_h") is not None and st.get("corners_a") is not None else None
        ),
        "feature_source": "provider_boxscore",
        "feature_quality": "observed" if total_shots is not None and total_sot is not None else "partial",
    }


def estimate_match_openness_and_uncertainty(
    league_slug: str,
    league_cn: str,
    home_team: str,
    away_team: str,
    home_form: Optional[Dict[str, Any]] = None,
    away_form: Optional[Dict[str, Any]] = None,
    ratings_map: Optional[Dict[str, Dict[str, Any]]] = None,
    box_stats: Optional[Dict[str, Any]] = None,
    home_rot: Optional[Dict[str, Any]] = None,
    away_rot: Optional[Dict[str, Any]] = None,
    expected_total_goals: Optional[float] = None,
) -> Tuple[float, float]:
    prof = get_comp_profile(league_slug, league_cn)
    hf = home_form or {}
    af = away_form or {}
    st = box_stats or {}

    # Pre-match openness is driven by each side's attack and defensive vulnerability,
    # not only a blended recent-goals average.
    h_gf = float(hf.get("avg_gf") or 0.0)
    h_ga = float(hf.get("avg_ga") or 0.0)
    a_gf = float(af.get("avg_gf") or 0.0)
    a_ga = float(af.get("avg_ga") or 0.0)
    hist_total = h_gf + h_ga + a_gf + a_ga if (hf.get("has_data") and af.get("has_data")) else 2.65
    historical_pace_term = clamp((hist_total - 2.35) / 2.4, 0.0, 1.0)
    if expected_total_goals is not None:
        lambda_pace_term = clamp((float(expected_total_goals) - 2.10) / 2.20, 0.0, 1.0)
        goal_pace_term = 0.55 * historical_pace_term + 0.45 * lambda_pace_term
    else:
        goal_pace_term = historical_pace_term
    both_attack = clamp(((h_gf + a_gf) - 2.2) / 2.0, 0.0, 1.0)
    both_defence_risk = clamp(((h_ga + a_ga) - 2.0) / 2.0, 0.0, 1.0)
    one_sided_risk = clamp(max(h_gf - a_ga, a_gf - h_ga) / 2.0, 0.0, 1.0)

    process_features = derive_match_process_features(st)
    shots_sum = process_features.get("shots_total")
    sot_sum = process_features.get("shots_on_target_total")
    shot_tempo_term = (
        clamp(float(shots_sum) * 0.012 + float(sot_sum) * 0.025, 0.0, 0.35)
        if shots_sum is not None and sot_sum is not None else 0.0
    )
    shot_quality_term = (
        clamp((float(process_features["shot_accuracy_total"]) - 0.28) * 0.30, -0.06, 0.10)
        if process_features.get("shot_accuracy_total") is not None else 0.0
    )
    comp_open_term = 0.08 if prof["kind"] == "CUP" else (0.05 if prof["kind"] == "EURO" else 0.0)
    openness = clamp(
        0.16 + 0.20 * goal_pace_term + 0.16 * both_attack
        + 0.16 * both_defence_risk + 0.04 * one_sided_risk
        + shot_tempo_term + shot_quality_term + comp_open_term,
        0.08, 0.95,
    )

    h_n = int(((ratings_map or {}).get(home_team) or {}).get("matches_learned") or 0)
    a_n = int(((ratings_map or {}).get(away_team) or {}).get("matches_learned") or 0)
    min_samples = min(h_n, a_n)
    sample_unc = clamp(1.0 - (min_samples / 12.0), 0.15, 0.90)

    rot_h = float((home_rot or {}).get("rotated_count") or 0)
    rot_a = float((away_rot or {}).get("rotated_count") or 0)
    rot_unc = clamp((rot_h + rot_a) / 14.0, 0.0, 0.45)

    if st.get("injury_data_available"):
        inj_cnt = len(st.get("espn_injuries") or [])
        inj_unc = clamp(inj_cnt * 0.06, 0.0, 0.30)
    else:
        # Missing injury feed increases forecast uncertainty; it is not treated
        # as a verified clean bill of health.
        inj_unc = 0.06

    red_unc = 0.25 if (int(st.get("red_h") or 0) > 0 or int(st.get("red_a") or 0) > 0) else 0.0
    cup_unc = 0.12 if prof["kind"] == "CUP" else 0.0

    # Historical discipline is a low-weight uncertainty signal, not a direct
    # goal-rate bonus. Red cards observed in the current match are live evidence
    # and are not fed back into this pre-match calculation.
    h_disc = (ratings_map or {}).get(home_team, {}).get("discipline_profile") or {}
    a_disc = (ratings_map or {}).get(away_team, {}).get("discipline_profile") or {}
    yellow_rate = float(h_disc.get("yellow_per_match") or 0.0) + float(a_disc.get("yellow_per_match") or 0.0)
    red_rate = float(h_disc.get("red_per_match") or 0.0) + float(a_disc.get("red_per_match") or 0.0)
    discipline_unc = clamp(0.10 * red_rate + 0.02 * max(0.0, yellow_rate - 3.0), 0.0, 0.12)

    uncertainty = clamp(
        0.45 * sample_unc + 0.35 * rot_unc + inj_unc + red_unc + cup_unc + discipline_unc,
        0.08, 0.95,
    )
    return round(openness, 4), round(uncertainty, 4)


def _compute_env_coupling_gamma(
    lam_h_rem: float,
    lam_a_rem: float,
    cur_h: int = 0,
    cur_a: int = 0,
    base_disp: float = 0.14,
    openness_score: float = 0.50,
    is_live: bool = False,
) -> float:
    tot_expected = float(lam_h_rem) + float(lam_a_rem) + float(cur_h) + float(cur_a)
    gamma = (
        0.08
        + max(0.0, float(openness_score) - 0.45) * 0.45
        + max(0.0, float(base_disp) - 0.12) * 0.60
        + max(0.0, tot_expected - 2.60) * 0.07
    )
    if is_live and (int(cur_h) + int(cur_a)) >= 1:
        gamma += 0.08
    if is_live and abs(int(cur_h) - int(cur_a)) >= 1 and (int(cur_h) + int(cur_a)) >= 2:
        gamma += 0.05
    return clamp(gamma, 0.05, 0.60)


def _build_match_env_states(
    lam_h: float,
    lam_a: float,
    gamma: float,
    openness_score: float,
) -> List[Tuple[float, float, float, str]]:
    """
    Five-state pre-match score environment mixture.
    Each state changes home/away scoring independently. Multipliers are
    normalized so the weighted expected goals remain equal to input lambdas.
    """
    lh = max(0.05, float(lam_h))
    la = max(0.05, float(lam_a))
    total = lh + la
    imbalance = (lh - la) / max(0.25, total)
    open_c = clamp(openness_score, 0.0, 1.0)
    g = clamp(gamma, 0.05, 0.60)

    # Smooth evidence scores; no hard "big score" bonus.
    scores = {
        "LOW": 1.10 - 1.35 * open_c + 0.25 * (2.5 - total),
        "BALANCED": 0.70 - 1.10 * abs(imbalance) - 0.25 * abs(open_c - 0.48),
        "OPEN_BOTH": -0.15 + 1.55 * open_c + 0.30 * min(total - 2.4, 1.5),
        "HOME_DOMINANT": -0.35 + 2.20 * max(0.0, imbalance) + 0.18 * max(0.0, lh - 1.7),
        "AWAY_DOMINANT": -0.35 + 2.20 * max(0.0, -imbalance) + 0.18 * max(0.0, la - 1.7),
    }
    # Keep state selection temperature independent from gamma. Gamma is the
    # environment-coupling strength and must control how far each state moves
    # scoring rates away from the neutral multiplier (1.0).
    temperature = 0.90
    exp_scores = {k: math.exp(clamp(v / temperature, -8.0, 8.0)) for k, v in scores.items()}
    denom = sum(exp_scores.values()) or 1.0
    weights = {k: v / denom for k, v in exp_scores.items()}

    # Environment-specific changes in scoring rates. Scale their amplitude
    # smoothly with gamma; preserve a meaningful floor while preventing
    # extreme coupling from exceeding the original state profiles.
    base_profiles = {
        "LOW": (0.84, 0.84),
        "BALANCED": (1.00, 1.00),
        "OPEN_BOTH": (1.13, 1.13),
        "HOME_DOMINANT": (1.20, 0.86),
        "AWAY_DOMINANT": (0.86, 1.20),
    }
    coupling_strength = clamp(g / 0.30, 0.25, 1.0)
    profiles = {
        key: (1.0 + coupling_strength * (value[0] - 1.0),
              1.0 + coupling_strength * (value[1] - 1.0))
        for key, value in base_profiles.items()
    }
    # Normalize each side separately to preserve its unconditional mean lambda.
    mean_h = sum(weights[k] * profiles[k][0] for k in profiles)
    mean_a = sum(weights[k] * profiles[k][1] for k in profiles)
    return [
        (weights[k], profiles[k][0] / max(0.01, mean_h),
         profiles[k][1] / max(0.01, mean_a), k)
        for k in profiles
    ]


def _build_normalized_joint_mass(
    lam_h_rem: float,
    lam_a_rem: float,
    cur_h: int = 0,
    cur_a: int = 0,
    use_dc: bool = False,
    max_add: int = 15,
    base_disp: float = 0.14,
    openness_score: float = 0.50,
    uncertainty_score: float = 0.35,
    is_live: bool = False,
    calibrated_phi_h: Optional[float] = None,
    calibrated_phi_a: Optional[float] = None,
    calibrated_weight: Optional[float] = None,
) -> Tuple[float, float, float, float, List[Tuple[int, int, int, int, float]]]:
    r_h = compute_dispersion_r(lam_h_rem, lam_a_rem, base_disp, openness_score, uncertainty_score, calibrated_phi_h, calibrated_weight)
    r_a = compute_dispersion_r(lam_a_rem, lam_h_rem, base_disp, openness_score, uncertainty_score, calibrated_phi_a, calibrated_weight)
    gamma = _compute_env_coupling_gamma(
        lam_h_rem=lam_h_rem,
        lam_a_rem=lam_a_rem,
        cur_h=cur_h,
        cur_a=cur_a,
        base_disp=base_disp,
        openness_score=openness_score,
        is_live=is_live,
    )
    # Use the same score-environment mixture for pre-match and live forecasts.
    # State multipliers are normalized per side, so the unconditional expected
    # goals remain exactly equal to the supplied lambdas. The feature can be
    # disabled immediately with DFIS_PREMATCH_ENV_MIXTURE=false.
    use_environment_mixture = bool(is_live or PREMATCH_ENV_MIXTURE_ENABLED)
    env_states = (
        _build_match_env_states(
            lam_h=lam_h_rem,
            lam_a=lam_a_rem,
            gamma=gamma,
            openness_score=openness_score,
        )
        if use_environment_mixture else [(1.0, 1.0, 1.0, "PREMATCH_BASELINE")]
    )

    entries: List[Tuple[int, int, int, int, float]] = []
    raw_sum = 0.0

    for w_env, mult_h, mult_a, env_name in env_states:
        lh_g = max(0.001, float(lam_h_rem) * mult_h)
        la_g = max(0.001, float(lam_a_rem) * mult_a)

        ph_list = [_negbin_pmf(dh, lh_g, r_h) for dh in range(max_add + 1)]
        pa_list = [_negbin_pmf(da, la_g, r_a) for da in range(max_add + 1)]

        for dh in range(max_add + 1):
            ph = ph_list[dh]
            for da in range(max_add + 1):
                pa = pa_list[da]
                # Fixed Dixon-Coles rho=-0.10 systematically boosts 0-0 and 1-1.
                # Keep the low-score correction disabled until rho is estimated
                # from archived, timestamp-safe forecasts and validated out of sample.
                tau = 1.0
                mass = max(0.0, w_env * ph * pa * tau)
                if mass > 0.0:
                    fh = max(0, int(cur_h) + dh)
                    fa = max(0, int(cur_a) + da)
                    entries.append((dh, da, fh, fa, mass))
                    raw_sum += mass

    if raw_sum <= 0.0:
        return 0.0, 0.0, 0.0, 1.0, []

    norm_entries = [(dh, da, fh, fa, mass / raw_sum) for dh, da, fh, fa, mass in entries]
    return r_h, r_a, gamma, raw_sum, norm_entries


def compute_outcome_and_matrix(
    lam_h_rem: float,
    lam_a_rem: float,
    cur_h: int = 0,
    cur_a: int = 0,
    use_dc: bool = False,
    base_disp: float = 0.14,
    openness_score: float = 0.50,
    uncertainty_score: float = 0.35,
    is_live: bool = False,
    calibrated_phi_h: Optional[float] = None,
    calibrated_phi_a: Optional[float] = None,
    calibrated_weight: Optional[float] = None,
) -> Tuple[float, float, float, Dict[str, float], Dict[str, float]]:
    r_h, r_a, gamma, _, norm_entries = _build_normalized_joint_mass(
        lam_h_rem=lam_h_rem,
        lam_a_rem=lam_a_rem,
        cur_h=cur_h,
        cur_a=cur_a,
        use_dc=use_dc,
        max_add=15,
        base_disp=base_disp,
        openness_score=openness_score,
        uncertainty_score=uncertainty_score,
        is_live=is_live,
        calibrated_phi_h=calibrated_phi_h,
        calibrated_phi_a=calibrated_phi_a,
        calibrated_weight=calibrated_weight,
    )
    environment_state_weights = (
        {
            state: round(weight, 6)
            for weight, _, _, state in _build_match_env_states(
                lam_h=lam_h_rem,
                lam_a=lam_a_rem,
                gamma=gamma,
                openness_score=openness_score,
            )
        }
        if (is_live or PREMATCH_ENV_MIXTURE_ENABLED)
        else {"PREMATCH_BASELINE": 1.0}
    )

    p_home = 0.0
    p_draw = 0.0
    p_away = 0.0
    raw_8x8: Dict[str, float] = {}
    raw_overflow_scores: Dict[str, float] = {}

    p_matrix_0_7 = 0.0
    p_home_only_8plus = 0.0
    p_away_only_8plus = 0.0
    p_joint_8plus = 0.0
    p_tail_home_win = 0.0
    p_tail_draw = 0.0
    p_tail_away_win = 0.0
    p_tail_joint_home_win = 0.0
    p_tail_joint_draw = 0.0
    p_tail_joint_away_win = 0.0
    p_home_zero_draw = 0.0
    p_home_zero_away_win = 0.0
    p_away_zero_home_win = 0.0
    p_away_zero_draw = 0.0
    # Expected goals are means, not guaranteed scoring quotas. Keep each side's
    # full-distribution probability of finishing on zero goals, including tails.
    p_home_zero_goals = 0.0
    p_away_zero_goals = 0.0

    for _, _, fh, fa, prob in norm_entries:
        if fh == 0:
            p_home_zero_goals += prob
            if fa == 0:
                p_home_zero_draw += prob
            else:
                p_home_zero_away_win += prob
        if fa == 0:
            p_away_zero_goals += prob
            if fh == 0:
                p_away_zero_draw += prob
            else:
                p_away_zero_home_win += prob
        if fh > fa:
            p_home += prob
        elif fh == fa:
            p_draw += prob
        else:
            p_away += prob

        h_8p = fh >= 8
        a_8p = fa >= 8
        if h_8p or a_8p:
            raw_overflow_scores[f"{fh}-{fa}"] = raw_overflow_scores.get(f"{fh}-{fa}", 0.0) + prob
            if fh > fa:
                p_tail_home_win += prob
                if h_8p and a_8p:
                    p_tail_joint_home_win += prob
            elif fh == fa:
                p_tail_draw += prob
                if h_8p and a_8p:
                    p_tail_joint_draw += prob
            else:
                p_tail_away_win += prob
                if h_8p and a_8p:
                    p_tail_joint_away_win += prob
        if h_8p and a_8p:
            p_joint_8plus += prob
        elif h_8p and not a_8p:
            p_home_only_8plus += prob
        elif a_8p and not h_8p:
            p_away_only_8plus += prob
        else:
            p_matrix_0_7 += prob
            raw_8x8[f"{fh}-{fa}"] = raw_8x8.get(f"{fh}-{fa}", 0.0) + prob

    full_8x8: Dict[str, float] = {
        f"{h}-{a}": round(raw_8x8.get(f"{h}-{a}", 0.0), 8)
        for h in range(8)
        for a in range(8)
    }

    top_exact = max(norm_entries, key=lambda item: item[4]) if norm_entries else None
    tail_summary = {
        "tail_matrix_0_7": round(p_matrix_0_7, 8),
        "tail_home_8plus": round(p_home_only_8plus, 8),
        "tail_away_8plus": round(p_away_only_8plus, 8),
        "tail_joint_8plus": round(p_joint_8plus, 8),
        "tail_other_overflow": round(p_home_only_8plus + p_away_only_8plus + p_joint_8plus, 8),
        "tail_home_win": round(p_tail_home_win, 8),
        "tail_draw": round(p_tail_draw, 8),
        "tail_away_win": round(p_tail_away_win, 8),
        "tail_joint_home_win": round(p_tail_joint_home_win, 8),
        "tail_joint_draw": round(p_tail_joint_draw, 8),
        "tail_joint_away_win": round(p_tail_joint_away_win, 8),
        "overflow_scorelines": ({
            key: round(value, 8) for key, value in raw_overflow_scores.items()
        } if not is_live else {}),
        "home_zero_goals_draw_component": round(p_home_zero_draw, 8),
        "home_zero_goals_away_win_component": round(p_home_zero_away_win, 8),
        "away_zero_goals_home_win_component": round(p_away_zero_home_win, 8),
        "away_zero_goals_draw_component": round(p_away_zero_draw, 8),
        "most_likely_score": f"{top_exact[2]}-{top_exact[3]}" if top_exact else None,
        "most_likely_score_probability": round(top_exact[4], 8) if top_exact else None,
        "prob_home_zero_goals": round(p_home_zero_goals, 8),
        "prob_away_zero_goals": round(p_away_zero_goals, 8),
        "env_coupling_gamma": round(gamma, 4),
        "negbin_r_h": r_h,
        "negbin_r_a": r_a,
        "openness_score": openness_score,
        "uncertainty_score": uncertainty_score,
        "environment_state_weights": environment_state_weights,
        "probability_model_version": "DFIS-NB-env-mixture-v3-gamma-coupling-form-defence-baseline" if (is_live or PREMATCH_ENV_MIXTURE_ENABLED) else "DFIS-NB-independent-v2-form-defence-baseline",
        "prematch_env_mixture_enabled": bool((not is_live) and PREMATCH_ENV_MIXTURE_ENABLED),
    }

    return round(p_home, 8), round(p_draw, 8), round(p_away, 8), full_8x8, tail_summary



def compute_outcome_from_live_scoreline_distribution(
    scoreline_distribution: Dict[str, float],
) -> Tuple[float, float, float, Dict[str, float], Dict[str, float]]:
    """Aggregate the dynamic joint scoreline distribution without refitting it to independent goal counts."""
    p_home = p_draw = p_away = 0.0
    raw_matrix: Dict[str, float] = {}
    tail_matrix_0_7 = 0.0
    tail_home_8plus = 0.0
    tail_away_8plus = 0.0
    tail_joint_8plus = 0.0

    for score, raw_prob in scoreline_distribution.items():
        try:
            home_final, away_final = (int(part) for part in score.split("-", 1))
            prob = max(0.0, float(raw_prob))
        except (TypeError, ValueError):
            continue
        if prob <= 0.0:
            continue
        if home_final > away_final:
            p_home += prob
        elif home_final == away_final:
            p_draw += prob
        else:
            p_away += prob

        home_overflow = home_final >= 8
        away_overflow = away_final >= 8
        if home_overflow and away_overflow:
            tail_joint_8plus += prob
        elif home_overflow:
            tail_home_8plus += prob
        elif away_overflow:
            tail_away_8plus += prob
        else:
            tail_matrix_0_7 += prob
            key = f"{home_final}-{away_final}"
            raw_matrix[key] = raw_matrix.get(key, 0.0) + prob

    total = p_home + p_draw + p_away
    if total <= 0.0:
        return 0.0, 0.0, 0.0, {f"{h}-{a}": 0.0 for h in range(8) for a in range(8)}, {
            "tail_matrix_0_7": 0.0, "tail_home_8plus": 0.0,
            "tail_away_8plus": 0.0, "tail_joint_8plus": 0.0,
            "tail_other_overflow": 0.0, "scoreline_distribution_mass": 0.0,
        }

    full_matrix = {
        f"{h}-{a}": round(raw_matrix.get(f"{h}-{a}", 0.0) / total, 8)
        for h in range(8) for a in range(8)
    }
    tail = {
        "tail_matrix_0_7": round(tail_matrix_0_7 / total, 8),
        "tail_home_8plus": round(tail_home_8plus / total, 8),
        "tail_away_8plus": round(tail_away_8plus / total, 8),
        "tail_joint_8plus": round(tail_joint_8plus / total, 8),
        "tail_other_overflow": round((tail_home_8plus + tail_away_8plus + tail_joint_8plus) / total, 8),
        "scoreline_distribution_mass": round(total, 8),
        "scoreline_model": "minute_step_competing_hazards_joint_scoreline_v2",
    }
    return round(p_home / total, 4), round(p_draw / total, 4), round(p_away / total, 4), full_matrix, tail



def select_realistic_score(
    score_matrix: Dict[str, float],
    lam_h: float,
    lam_a: float,
    prob_home: float,
    prob_draw: float,
    prob_away: float,
    home_team: str = "主队",
    away_team: str = "客队",
    tail_summary: Optional[Dict[str, Any]] = None,
    home_form: Optional[Dict[str, Any]] = None,
    away_form: Optional[Dict[str, Any]] = None,
    lineup_home: Optional[Dict[str, Any]] = None,
    lineup_away: Optional[Dict[str, Any]] = None,
    lineup_confirmed: bool = False,
    openness_score: Optional[float] = None,
    uncertainty_score: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """
    Choose a data-informed representative score, not the global single-cell mode.

    1) Select the most supported 1X2 outcome.
    2) Within that outcome, rank scores by exact joint mass, same-outcome
       neighbourhood support, and fit to the expected total-goal / goal-difference
       centre. Recent form and lineup strength provide small, reliability-shrunk
       context adjustments. The underlying matrix and 1X2 probabilities are untouched.
    """
    try:
        lh = max(0.0, float(lam_h))
        la = max(0.0, float(lam_a))
        probs = {
            "HOME": clamp(float(prob_home), 0.0, 1.0),
            "DRAW": clamp(float(prob_draw), 0.0, 1.0),
            "AWAY": clamp(float(prob_away), 0.0, 1.0),
        }
    except (TypeError, ValueError):
        return None

    summary = tail_summary or {}
    candidates: List[Dict[str, Any]] = []
    for key, raw_prob in (score_matrix or {}).items():
        match = re.fullmatch(r"(\d+)-(\d+)", str(key).strip())
        if not match:
            continue
        try:
            h, a = int(match.group(1)), int(match.group(2))
            probability = max(0.0, float(raw_prob))
        except (TypeError, ValueError):
            continue
        if probability > 0.0:
            candidates.append({"home": h, "away": a, "probability": probability})

    # The complete distribution can contain scores beyond the visible 8x8 matrix.
    model_top_score = str(summary.get("most_likely_score") or "").strip()
    model_top_probability = 0.0
    top_match = re.fullmatch(r"(\d+)-(\d+)", model_top_score)
    if top_match:
        try:
            top_h, top_a = int(top_match.group(1)), int(top_match.group(2))
            model_top_probability = max(0.0, float(summary.get("most_likely_score_probability") or 0.0))
            if model_top_probability > 0.0 and not any(
                item["home"] == top_h and item["away"] == top_a for item in candidates
            ):
                candidates.append({
                    "home": top_h, "away": top_a,
                    "probability": model_top_probability,
                })
        except (TypeError, ValueError):
            model_top_score = ""
            model_top_probability = 0.0

    if not candidates:
        return None

    if not model_top_score:
        matrix_top = max(candidates, key=lambda item: item["probability"])
        model_top_score = f'{matrix_top["home"]}-{matrix_top["away"]}'
        model_top_probability = matrix_top["probability"]

    best_outcome, best_outcome_prob = max(probs.items(), key=lambda item: item[1])
    second_outcome_prob = sorted(probs.values(), reverse=True)[1]
    direction_gap = max(0.0, best_outcome_prob - second_outcome_prob)

    def outcome_of(item: Dict[str, Any]) -> str:
        h, a = item["home"], item["away"]
        return "HOME" if h > a else ("DRAW" if h == a else "AWAY")

    # Do not ban draws: if the draw is the strongest 1X2 outcome, the realistic
    # score is selected from draw candidates. Otherwise avoid letting a draw cell
    # win solely because it is the largest individual cell in the full matrix.
    outcome_candidates = [item for item in candidates if outcome_of(item) == best_outcome]
    if not outcome_candidates:
        outcome_candidates = candidates

    def form_net(form: Optional[Dict[str, Any]]) -> Optional[float]:
        f = form or {}
        if not f.get("has_data"):
            return None
        try:
            return float(f.get("avg_gf") or 0.0) - float(f.get("avg_ga") or 0.0)
        except (TypeError, ValueError):
            return None

    h_form_net = form_net(home_form)
    a_form_net = form_net(away_form)
    form_signal = (
        0.5 * (h_form_net - a_form_net)
        if h_form_net is not None and a_form_net is not None else 0.0
    )

    lh_report = lineup_home or {}
    la_report = lineup_away or {}
    try:
        lineup_signal = (
            (float(lh_report.get("attack_index", 1.0)) - float(la_report.get("defense_index", 1.0)))
            - (float(la_report.get("attack_index", 1.0)) - float(lh_report.get("defense_index", 1.0)))
        )
    except (TypeError, ValueError):
        lineup_signal = 0.0

    openness = clamp(float(openness_score if openness_score is not None else summary.get("openness_score", 0.5)), 0.0, 1.0)
    uncertainty = clamp(float(uncertainty_score if uncertainty_score is not None else summary.get("uncertainty_score", 0.35)), 0.0, 1.0)
    context_reliability = 1.0 - 0.5 * uncertainty

    # λ remains the primary scoring centre. Form and lineup are deliberately
    # small, confidence-shrunk adjustments so the same evidence is not counted twice.
    target_total = max(0.15, lh + la + 0.10 * (openness - 0.5))
    target_difference = (
        (lh - la)
        + context_reliability * 0.12 * clamp(form_signal, -2.0, 2.0)
        + context_reliability * 0.16 * clamp(lineup_signal, -1.0, 1.0)
    )
    goal_scale = math.sqrt(target_total + 1.0)

    def score_outcome_label(outcome: str) -> str:
        return {
            "HOME": f"{home_team}胜方向",
            "DRAW": "平局方向",
            "AWAY": f"{away_team}胜方向",
        }[outcome]

    for item in outcome_candidates:
        h, a = item["home"], item["away"]
        neighbourhood_mass = sum(
            other["probability"] for other in outcome_candidates
            if abs(other["home"] - h) <= 1 and abs(other["away"] - a) <= 1
        )
        total_error = abs((h + a) - target_total) / goal_scale
        difference_error = abs((h - a) - target_difference) / goal_scale
        goal_fit = math.exp(-0.45 * total_error - 0.55 * difference_error)

        # Geometric score keeps each evidence channel meaningful and bounded.
        # This is a ranking score, not a probability.
        item["neighbourhood_mass"] = neighbourhood_mass
        item["goal_fit"] = goal_fit
        item["selection_score"] = (
            max(item["probability"], 1e-12) ** 0.50
            * max(neighbourhood_mass, 1e-12) ** 0.25
            * max(goal_fit, 1e-12) ** 0.25
        )

    selected = max(outcome_candidates, key=lambda item: item["selection_score"])
    selected_h, selected_a = selected["home"], selected["away"]
    selected_probability = selected["probability"]
    score_outcome = outcome_of(selected)

    confidence_label = (
        "方向较明确" if direction_gap >= 0.15
        else ("方向有倾向" if direction_gap >= 0.08 else "方向接近")
    )
    same_as_top = f"{selected_h}-{selected_a}" == model_top_score
    form_available = h_form_net is not None and a_form_net is not None
    lineup_available = bool(
        lineup_confirmed
        or int(lh_report.get("key_starters_in_count") or 0) > 0
        or int(la_report.get("key_starters_in_count") or 0) > 0
    )

    return {
        "home_goals": selected_h,
        "away_goals": selected_a,
        "score": f"{selected_h}-{selected_a}",
        "matrix_probability": round(selected_probability, 8),
        "model_top_score": model_top_score,
        "model_top_probability": round(model_top_probability, 8),
        "same_as_model_top": same_as_top,
        "local_support_probability": round(selected["neighbourhood_mass"], 8),
        "goal_fit_score": round(selected["goal_fit"], 6),
        "selection_score": round(selected["selection_score"], 8),
        "preferred_outcome": best_outcome,
        "preferred_outcome_probability": round(best_outcome_prob, 6),
        "score_outcome": score_outcome,
        "score_outcome_label": score_outcome_label(score_outcome),
        "direction_is_clear": direction_gap >= 0.05,
        "direction_gap": round(direction_gap, 6),
        "direction_label": score_outcome_label(best_outcome),
        "direction_confidence": confidence_label,
        "target_total_goals": round(target_total, 3),
        "target_goal_difference": round(target_difference, 3),
        "lambda_home": round(lh, 3),
        "lambda_away": round(la, 3),
        "openness_score": round(openness, 4),
        "uncertainty_score": round(uncertainty, 4),
        "form_signal": round(form_signal, 4) if form_available else None,
        "lineup_signal": round(lineup_signal, 4) if lineup_available else None,
        "method": "outcome_conditioned_cluster_representative_v3",
        "is_probability_prediction": False,
        "reason": (
            f"先按胜平负分布选择 {score_outcome_label(best_outcome)} "
            f"（{best_outcome_prob * 100:.1f}%），再在该结果方向内综合精确比分概率、"
            "相邻比分（双方各±1球）支持度，以及 λ 总进球/净胜球中枢进行排序；"
            f"近期攻防状态{'已纳入' if form_available else '数据不足未纳入'}，"
            f"首发攻防强度{'已纳入' if lineup_available else '数据不足未纳入'}。"
            "这是数据综合代表比分，不是单一矩阵格子的概率排名；原始概率矩阵不变。"
        ),
    }



def _apply_probability_calibration_to_joint(
    prob_home: float, prob_draw: float, prob_away: float,
    score_matrix: Dict[str, float], tail: Dict[str, Any],
    calibrator: Optional[Dict[str, Any]],
) -> Tuple[float, float, float, Dict[str, float], Dict[str, Any], Dict[str, Any]]:
    """Apply 1X2 calibration to every scoreline, including the overflow distribution."""
    calibrated, diagnostics = apply_probability_calibrator(
        calibrator, [prob_home, prob_draw, prob_away]
    )
    if not diagnostics.get("applied"):
        return prob_home, prob_draw, prob_away, score_matrix, tail, diagnostics
    original = [max(1e-10, float(prob_home)), max(1e-10, float(prob_draw)),
                max(1e-10, float(prob_away))]
    factors = [calibrated[i] / original[i] for i in range(3)]

    def outcome_index(home: int, away: int) -> int:
        return 0 if home > away else (1 if home == away else 2)

    def scale_scorelines(source: Dict[str, Any]) -> Dict[str, float]:
        adjusted: Dict[str, float] = {}
        for key, raw in (source or {}).items():
            match = re.fullmatch(r"(\d+)-(\d+)", str(key))
            if not match:
                continue
            idx = outcome_index(int(match.group(1)), int(match.group(2)))
            adjusted[str(key)] = round(float(raw) * factors[idx], 8)
        return adjusted

    adjusted_matrix = scale_scorelines(score_matrix)
    adjusted_tail = dict(tail or {})
    adjusted_overflow = scale_scorelines(
        adjusted_tail.get("overflow_scorelines")
        if isinstance(adjusted_tail.get("overflow_scorelines"), dict) else {}
    )
    adjusted_tail["overflow_scorelines"] = adjusted_overflow

    # Rebuild every overflow partition from its scorelines after class scaling.
    overflow_items = []
    for key, value in adjusted_overflow.items():
        match = re.fullmatch(r"(\d+)-(\d+)", key)
        if not match:
            continue
        home, away = int(match.group(1)), int(match.group(2))
        overflow_items.append((home, away, value))
    adjusted_tail["tail_home_8plus"] = round(
        sum(value for home, away, value in overflow_items if home >= 8 and away < 8), 8)
    adjusted_tail["tail_away_8plus"] = round(
        sum(value for home, away, value in overflow_items if away >= 8 and home < 8), 8)
    adjusted_tail["tail_joint_8plus"] = round(
        sum(value for home, away, value in overflow_items if home >= 8 and away >= 8), 8)
    adjusted_tail["tail_other_overflow"] = round(
        sum(value for _, _, value in overflow_items), 8)
    adjusted_tail["tail_home_win"] = round(
        sum(value for home, away, value in overflow_items if home > away), 8)
    adjusted_tail["tail_draw"] = round(
        sum(value for home, away, value in overflow_items if home == away), 8)
    adjusted_tail["tail_away_win"] = round(
        sum(value for home, away, value in overflow_items if home < away), 8)
    adjusted_tail["tail_joint_home_win"] = round(
        sum(value for home, away, value in overflow_items
            if home >= 8 and away >= 8 and home > away), 8)
    adjusted_tail["tail_joint_draw"] = round(
        sum(value for home, away, value in overflow_items
            if home >= 8 and away >= 8 and home == away), 8)
    adjusted_tail["tail_joint_away_win"] = round(
        sum(value for home, away, value in overflow_items
            if home >= 8 and away >= 8 and home < away), 8)
    adjusted_tail["tail_matrix_0_7"] = round(sum(adjusted_matrix.values()), 8)

    # Recompute zero-goal marginals from outcome-specific components across
    # the complete distribution, including all overflow scorelines.
    adjusted_tail["home_zero_goals_draw_component"] = round(
        float(adjusted_tail.get("home_zero_goals_draw_component") or 0.0) * factors[1], 8)
    adjusted_tail["home_zero_goals_away_win_component"] = round(
        float(adjusted_tail.get("home_zero_goals_away_win_component") or 0.0) * factors[2], 8)
    adjusted_tail["away_zero_goals_home_win_component"] = round(
        float(adjusted_tail.get("away_zero_goals_home_win_component") or 0.0) * factors[0], 8)
    adjusted_tail["away_zero_goals_draw_component"] = round(
        float(adjusted_tail.get("away_zero_goals_draw_component") or 0.0) * factors[1], 8)
    adjusted_tail["prob_home_zero_goals"] = round(
        float(adjusted_tail["home_zero_goals_draw_component"])
        + float(adjusted_tail["home_zero_goals_away_win_component"]), 8)
    adjusted_tail["prob_away_zero_goals"] = round(
        float(adjusted_tail["away_zero_goals_home_win_component"])
        + float(adjusted_tail["away_zero_goals_draw_component"]), 8)

    all_scores = list(adjusted_matrix.items()) + list(adjusted_overflow.items())
    if all_scores:
        best_score, best_probability = max(all_scores, key=lambda item: item[1])
        adjusted_tail["most_likely_score"] = best_score
        adjusted_tail["most_likely_score_probability"] = round(best_probability, 8)
    adjusted_tail["probability_calibration"] = diagnostics
    return calibrated[0], calibrated[1], calibrated[2], adjusted_matrix, adjusted_tail, diagnostics


def compute_goal_market_probs(
    lam_h_rem: float,
    lam_a_rem: float,
    cur_h: int = 0,
    cur_a: int = 0,
    use_dc: bool = False,
    max_add: int = 15,
    base_disp: float = 0.14,
    openness_score: float = 0.50,
    uncertainty_score: float = 0.35,
    is_live: bool = False,
) -> Dict[str, Any]:
    _, _, _, _, norm_entries = _build_normalized_joint_mass(
        lam_h_rem=lam_h_rem,
        lam_a_rem=lam_a_rem,
        cur_h=cur_h,
        cur_a=cur_a,
        use_dc=use_dc,
        max_add=max_add,
        base_disp=base_disp,
        openness_score=openness_score,
        uncertainty_score=uncertainty_score,
        is_live=is_live,
    )

    if not norm_entries:
        return {
            "over_under": {
                "over_0_5": 0.0, "under_0_5": 1.0,
                "over_1_5": 0.0, "under_1_5": 1.0,
                "over_2_5": 0.0, "under_2_5": 1.0,
                "over_3_5": 0.0, "under_3_5": 1.0,
                "over_4_5": 0.0, "under_4_5": 1.0,
            },
            "btts": {
                "yes": 0.0, "no": 1.0,
                "rem_yes": 0.0, "rem_no": 1.0,
                "home_to_score_rem": 0.0, "away_to_score_rem": 0.0,
            },
        }

    total_goal_probs: Dict[int, float] = {}
    rem_h_scored_prob = 0.0
    rem_a_scored_prob = 0.0
    rem_both_scored_prob = 0.0
    final_both_scored_prob = 0.0

    for dh, da, fh, fa, prob in norm_entries:
        tot_goals = fh + fa
        total_goal_probs[tot_goals] = total_goal_probs.get(tot_goals, 0.0) + prob
        if fh >= 1 and fa >= 1:
            final_both_scored_prob += prob
        if dh >= 1:
            rem_h_scored_prob += prob
        if da >= 1:
            rem_a_scored_prob += prob
        if dh >= 1 and da >= 1:
            rem_both_scored_prob += prob

    def pack_ou(threshold_min_goals: int) -> Tuple[float, float]:
        p_over = sum(p for g, p in total_goal_probs.items() if g >= threshold_min_goals)
        po = round(clamp(p_over, 0.0, 1.0), 4)
        pu = round(clamp(1.0 - po, 0.0, 1.0), 4)
        return po, pu

    o05, u05 = pack_ou(1)
    o15, u15 = pack_ou(2)
    o25, u25 = pack_ou(3)
    o35, u35 = pack_ou(4)
    o45, u45 = pack_ou(5)

    btts_yes = round(clamp(final_both_scored_prob, 0.0, 1.0), 4)
    btts_no = round(clamp(1.0 - btts_yes, 0.0, 1.0), 4)
    rem_btts_yes = round(clamp(rem_both_scored_prob, 0.0, 1.0), 4)
    rem_btts_no = round(clamp(1.0 - rem_btts_yes, 0.0, 1.0), 4)
    rem_h_score = round(clamp(rem_h_scored_prob, 0.0, 1.0), 4)
    rem_a_score = round(clamp(rem_a_scored_prob, 0.0, 1.0), 4)

    return {
        "over_under": {
            "over_0_5": o05, "under_0_5": u05,
            "over_1_5": o15, "under_1_5": u15,
            "over_2_5": o25, "under_2_5": u25,
            "over_3_5": o35, "under_3_5": u35,
            "over_4_5": o45, "under_4_5": u45,
        },
        "btts": {
            "yes": btts_yes,
            "no": btts_no,
            "rem_yes": rem_btts_yes,
            "rem_no": rem_btts_no,
            "home_to_score_rem": rem_h_score,
            "away_to_score_rem": rem_a_score,
        },
    }


def build_xg_and_ou_payload(
    norm_status: str,
    minute_val: int,
    home_score: int,
    away_score: int,
    adj_h: float,
    adj_a: float,
    lam_h_rem: float,
    lam_a_rem: float,
    base_disp: float = 0.14,
    openness_score: float = 0.50,
    uncertainty_score: float = 0.35,
) -> Dict[str, Any]:
    if norm_status == "SCHEDULED":
        rem_h = round(float(adj_h), 3)
        rem_a = round(float(adj_a), 3)
        xg_h = rem_h
        xg_a = rem_a
        markets = compute_goal_market_probs(
            lam_h_rem=rem_h,
            lam_a_rem=rem_a,
            cur_h=0,
            cur_a=0,
            use_dc=True,
            base_disp=base_disp,
            openness_score=openness_score,
            uncertainty_score=uncertainty_score,
            is_live=False,
        )
    elif norm_status == "FINISHED":
        rem_h = 0.0
        rem_a = 0.0
        xg_h = round(float(home_score), 3)
        xg_a = round(float(away_score), 3)
        tot = int(home_score) + int(away_score)
        both_scored = (int(home_score) >= 1 and int(away_score) >= 1)
        markets = {
            "over_under": {
                "over_0_5": 1.0 if tot >= 1 else 0.0, "under_0_5": 1.0 if tot < 1 else 0.0,
                "over_1_5": 1.0 if tot >= 2 else 0.0, "under_1_5": 1.0 if tot < 2 else 0.0,
                "over_2_5": 1.0 if tot >= 3 else 0.0, "under_2_5": 1.0 if tot < 3 else 0.0,
                "over_3_5": 1.0 if tot >= 4 else 0.0, "under_3_5": 1.0 if tot < 4 else 0.0,
                "over_4_5": 1.0 if tot >= 5 else 0.0, "under_4_5": 1.0 if tot < 5 else 0.0,
            },
            "btts": {
                "yes": 1.0 if both_scored else 0.0,
                "no": 0.0 if both_scored else 1.0,
                "rem_yes": 0.0,
                "rem_no": 1.0,
                "home_to_score_rem": 0.0,
                "away_to_score_rem": 0.0,
            },
        }
    else:
        rem_h = round(max(0.0, float(lam_h_rem)), 3)
        rem_a = round(max(0.0, float(lam_a_rem)), 3)
        played_frac = clamp(max(0, min(90, minute_val)) / 90.0, 0.0, 1.0)
        xg_h = round(adj_h * played_frac + rem_h, 3)
        xg_a = round(adj_a * played_frac + rem_a, 3)
        markets = compute_goal_market_probs(
            lam_h_rem=rem_h,
            lam_a_rem=rem_a,
            cur_h=home_score,
            cur_a=away_score,
            use_dc=False,
            base_disp=base_disp,
            openness_score=openness_score,
            uncertainty_score=uncertainty_score,
            is_live=True,
        )

    return {
        "xg_h": xg_h,
        "xg_a": xg_a,
        "xg_total": round(xg_h + xg_a, 3),
        "rem_xg_h": rem_h,
        "rem_xg_a": rem_a,
        "rem_xg_total": round(rem_h + rem_a, 3),
        "over_under": markets["over_under"],
        "btts": markets["btts"],
    }


def espn_match_phase(status_obj: Dict[str, Any]) -> str:
    """Normalize ESPN soccer period/status into regular, extra-time or shootout phases."""
    status_type = status_obj.get("type") or {}
    text = " ".join(str(status_obj.get(k) or "") for k in (
        "name", "description", "detail", "shortDetail", "displayName"
    ))
    text += " " + " ".join(str(status_type.get(k) or "") for k in (
        "name", "description", "detail", "shortDetail", "state"
    ))
    text = text.lower().replace("-", " ").replace("_", " ")
    try:
        period = int(status_obj.get("period") or 1)
    except (TypeError, ValueError):
        period = 1
    if period >= 5 or any(x in text for x in (
        "penalty shootout", "penalty shoot out", "penalties", "penalty kicks"
    )):
        return "PENALTIES"
    if period == 3 or "extra time 1" in text or "first extra time" in text:
        return "EXTRA_TIME_1"
    if period == 4 or "extra time 2" in text or "second extra time" in text or "extra time" in text:
        return "EXTRA_TIME_2"
    return "REGULAR"




def extract_match_score_breakdown(home_comp: Dict[str, Any], away_comp: Dict[str, Any], status_obj: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Separate regulation goals, extra-time goals and shootout score when ESPN exposes period linescores."""
    def periods(comp: Dict[str, Any]) -> Dict[int, int]:
        out: Dict[int, int] = {}
        raw = comp.get("linescores") or comp.get("linescores") or []
        if isinstance(raw, list):
            for idx, item in enumerate(raw, 1):
                if not isinstance(item, dict):
                    continue
                try:
                    period = int(item.get("period") or item.get("periodNumber") or idx)
                    value = int(float(item.get("value") if item.get("value") is not None else item.get("displayValue")))
                except (TypeError, ValueError):
                    continue
                if period > 0:
                    out[period] = value
        return out

    hp, ap = periods(home_comp), periods(away_comp)
    shoot_h = shoot_a = None
    phase = espn_match_phase(status_obj or {})
    has_extra = any(p > 2 for p in set(hp) | set(ap)) or phase in ("EXTRA_TIME_1", "EXTRA_TIME_2")
    home_final = int(home_comp.get("score") or 0)
    away_final = int(away_comp.get("score") or 0)
    if hp and ap and 1 in hp and 2 in hp and 1 in ap and 2 in ap:
        reg_h, reg_a = hp[1] + hp[2], ap[1] + ap[2]
        et_h = sum(v for p, v in hp.items() if p > 2 and p < 5)
        et_a = sum(v for p, v in ap.items() if p > 2 and p < 5)
        # ESPN can expose penalty kicks as period five; never count them as goals.
        if 5 in hp:
            shoot_h = hp[5]
        if 5 in ap:
            shoot_a = ap[5]
        reg_known = True
    elif not has_extra:
        reg_h, reg_a, et_h, et_a, reg_known = home_final, away_final, 0, 0, True
    else:
        reg_h = reg_a = et_h = et_a = None
        reg_known = False
    for comp, side in ((home_comp, "h"), (away_comp, "a")):
        shootout = comp.get("shootout") or comp.get("penalties") or {}
        if isinstance(shootout, dict):
            value = shootout.get("score")
            try:
                if value is not None:
                    if side == "h": shoot_h = int(value)
                    else: shoot_a = int(value)
            except (TypeError, ValueError):
                pass
    return {
        "regulation_home_score": reg_h, "regulation_away_score": reg_a,
        "extra_time_home_score": et_h, "extra_time_away_score": et_a,
        "penalties_home_score": shoot_h, "penalties_away_score": shoot_a,
        "regulation_score_known": reg_known,
    }


def parse_clock_info(status_obj: Dict[str, Any], norm_status: str) -> Tuple[int, str]:
    if norm_status == "SCHEDULED":
        return 0, "赛前"
    phase = espn_match_phase(status_obj)
    try:
        period = int(status_obj.get("period") or 1)
    except (TypeError, ValueError):
        period = 1
    # Some ESPN summary variants omit the numeric period but still provide
    # an explicit "Extra Time 1/2" phase. Infer only the phase index, not time.
    if phase == "EXTRA_TIME_1":
        period = max(period, 3)
    elif phase == "EXTRA_TIME_2":
        period = max(period, 4)
    elif phase == "PENALTIES":
        period = max(period, 5)
    if phase == "PENALTIES":
        return (120, "点球大战结束") if norm_status == "FINISHED" else (120, "点球大战")
    if norm_status == "FINISHED":
        if phase in ("EXTRA_TIME_1", "EXTRA_TIME_2"):
            return 120, "加时赛结束"
        return 90, "完赛终场"
    if norm_status == "PAUSED":
        if phase == "EXTRA_TIME_1":
            return 105, "加时赛中场休息"
        if phase == "EXTRA_TIME_2":
            return 120, "加时赛结束"
        return 45, "中场休息"
    disp = str(status_obj.get("displayClock") or "").strip()
    mmss = re.match(r"^(\d{1,3}):(\d{2})$", disp)
    if mmss:
        minute = int(mmss.group(1))
        if period == 2 and minute <= 45:
            minute += 45
        elif period == 3 and minute <= 15:
            minute += 90
        elif period == 4 and minute <= 15:
            minute += 105
        # ESPN can leave displayClock pinned at the end of the regulation
        # period while its numeric elapsed clock continues through stoppage.
        # Use the numeric clock as a second observation, never as a replacement
        # for a later displayClock value.
        try:
            raw_clock_seconds = max(0.0, float(status_obj.get("clock") or 0))
        except (TypeError, ValueError):
            raw_clock_seconds = 0.0
        if raw_clock_seconds > 0:
            raw_clock_minute = int(raw_clock_seconds // 60)
            if period == 2 and raw_clock_minute <= 45:
                raw_clock_minute += 45
            elif period == 3 and raw_clock_minute <= 15:
                raw_clock_minute += 90
            elif period == 4 and raw_clock_minute <= 15:
                raw_clock_minute += 105
            minute = max(minute, raw_clock_minute)
        label = f"90+{minute - 90}'" if period == 2 and minute > 90 else f"{minute}'"
        return minute, label
    m = re.match(r"^(\d+)(?:\+(\d+))?$", disp)
    if m:
        base_min = int(m.group(1))
        extra_min = int(m.group(2)) if m.group(2) else 0
        if period == 2 and base_min <= 45:
            base_min += 45
        elif period == 3 and base_min <= 15:
            base_min += 90
        elif period == 4 and base_min <= 15:
            base_min += 105
        label = f"{base_min}+{extra_min}'" if extra_min > 0 else f"{base_min}'"
        return base_min + extra_min, label
    clock_sec = float(status_obj.get("clock") or 0)
    approx_min = max(1, int(clock_sec // 60))
    if period == 2 and approx_min <= 45:
        approx_min += 45
    elif period == 3 and approx_min <= 15:
        approx_min += 90
    elif period == 4 and approx_min <= 15:
        approx_min += 105
    return approx_min, f"{approx_min}'"


def extract_concrete_events(
    summary_data: Dict[str, Any],
    home_team_id: str,
    home_name: str,
    away_name: str,
) -> List[Dict[str, Any]]:
    raw_events = summary_data.get("keyEvents") or []
    parsed: List[Dict[str, Any]] = []

    for idx, ev in enumerate(raw_events):
        ev_type_obj = ev.get("type") or {}
        type_text = str(
            ev_type_obj.get("text") or ev_type_obj.get("type")
            or ev_type_obj.get("abbreviation") or ev_type_obj.get("shortName") or ""
        ).lower()
        raw_text = str(ev.get("text") or ev.get("shortText") or "").strip()
        clock = str((ev.get("clock") or {}).get("displayValue") or "").strip()
        try:
            event_period = int(ev.get("period") or ((ev.get("periods") or {}).get("current")) or 0)
        except (TypeError, ValueError):
            event_period = 0
        low_raw = raw_text.lower()
        shootout_event = (
            event_period >= 5
            or "penalty shootout" in type_text
            or "penalty shoot-out" in type_text
            or "penalty shootout" in low_raw
            or "penalty shoot-out" in low_raw
            or "shootout" in type_text
            or "shoot out" in type_text
        )

        team_obj = ev.get("team") or {}
        t_id = str(team_obj.get("id") or "")
        if t_id and home_team_id:
            side_key = "HOME" if t_id == str(home_team_id) else "AWAY"
            side = f"主队({home_name})" if side_key == "HOME" else f"客队({away_name})"
        else:
            t_disp = str(team_obj.get("displayName") or "")
            side_key = "HOME" if t_disp == home_name else ("AWAY" if t_disp else "")
            side = f"主队({home_name})" if side_key == "HOME" else (f"客队({away_name})" if side_key == "AWAY" else "")

        participants = ev.get("participants") or []
        names: List[str] = []
        for p in participants:
            ath = p.get("athlete") or {}
            n = ath.get("displayName") or ath.get("shortName")
            if n:
                names.append(str(n).strip())

        ev_id = str(ev.get("id") or f"{clock}_{type_text}_{side_key}_{'_'.join(names)}")
        if shootout_event:
            outcome_text = f"{type_text} {low_raw}"
            missed = any(term in outcome_text for term in ("miss", "saved", "save", "off target", "wide"))
            scored = any(term in outcome_text for term in ("score", "scored", "goal", "converted", "made"))
            outcome = "MISS" if missed else ("SCORED" if scored else "UNKNOWN")
            player = names[0] if names else "球员待确认"
            result_cn = "罚进" if outcome == "SCORED" else ("罚失" if outcome == "MISS" else "结果待确认")
            parsed.append({
                "uid": ev_id, "type": "shootout_attempt", "side_key": side_key,
                "clock": clock or "点球大战", "side": side, "player": player,
                "shootout_outcome": outcome, "text_cn": f"⚽ 点球大战：{side} {player}{result_cn}",
            })

        elif any(term in type_text or term in low_raw for term in (
            "var", "video assistant referee", "goal overturned", "goal disallowed",
            "overturned", "decision overturned", "review completed",
        )):
            detail_text = raw_text or str(ev.get("shortText") or type_text or "VAR回看")
            parsed.append({
                "uid": ev_id, "type": "var_review", "side_key": side_key,
                "clock": clock, "side": side,
                "text_cn": f"📺 {clock} [{side}] VAR回看：{detail_text}",
            })

        elif ev.get("scoringPlay") or "goal" in type_text or "penalty - scored" in type_text:
            scorer = names[0] if len(names) >= 1 else "未知球员"
            assister = names[1] if len(names) >= 2 else ""
            is_penalty = ("penalty" in type_text or "penalty" in low_raw) and ("own goal" not in type_text and "own goal" not in low_raw)
            is_own_goal = ("own goal" in type_text or "own goal" in low_raw)

            if is_own_goal:
                detail = f"⚽ {clock} [{side}] {scorer} 乌龙球"
            elif is_penalty:
                detail = f"⚽ {clock} [{side}] {scorer} 点球破门"
            else:
                assist_str = f"（助攻：{assister}）" if assister else ""
                detail = f"⚽ {clock} [{side}] {scorer} 进球{assist_str}"

            parsed.append({
                "uid": ev_id,
                "type": "goal",
                "is_penalty": is_penalty,
                "is_own_goal": is_own_goal,
                "side_key": side_key,
                "clock": clock,
                "side": side,
                "text_cn": detail,
            })

        elif "penalty" in type_text or "penalty" in low_raw:
            reason_text = raw_text or str(ev.get("shortText") or "").strip()
            reason_source = f"{type_text} {reason_text}".lower()
            # A saved/missed penalty is the outcome of the kick, not the award
            # of a penalty. Keep it as its own event so commentary and models
            # do not describe a completed attempt as a newly awarded spot kick.
            if "saved" in reason_source:
                player = names[0] if names else "球员待确认"
                parsed.append({
                    "uid": ev_id, "type": "penalty_saved", "side_key": side_key,
                    "clock": clock, "side": side, "player": player,
                    "text_cn": f"🧤 {clock} [{side}] {player} 点球被扑出",
                })
                continue
            if any(term in reason_source for term in ("missed", "off target", "wide", "hit the post")):
                player = names[0] if names else "球员待确认"
                parsed.append({
                    "uid": ev_id, "type": "penalty_missed", "side_key": side_key,
                    "clock": clock, "side": side, "player": player,
                    "text_cn": f"❌ {clock} [{side}] {player} 点球罚失",
                })
                continue
            if "handball" in reason_source or "hand ball" in reason_source:
                reason_category, reason_cn = "handball", "手球"
            elif any(term in reason_source for term in ("foul", "tripping", "holding", "pushing", "pushed", "pulled")):
                reason_category, reason_cn = "foul", "犯规"
            else:
                reason_category, reason_cn = "unknown", "原因未明确"
            player = names[0] if names else ""
            if reason_category == "handball":
                detail = f"⚖️ {clock} [{side}] 因手球获得点球"
            elif reason_category == "foul":
                detail = f"⚖️ {clock} [{side}] 因禁区内犯规获得点球"
            else:
                detail = f"⚖️ {clock} [{side}] 获得点球"
            parsed.append({
                "uid": ev_id, "type": "penalty_awarded", "side_key": side_key,
                "clock": clock, "side": side, "player": player,
                "penalty_reason_category": reason_category,
                "penalty_reason_text": reason_text, "text_cn": detail,
            })

        elif ev.get("redCard") or "red card" in type_text or "red card" in low_raw:
            player = names[0] if names else "未知球员"
            is_second_yellow = "second yellow" in low_raw or "second yellow" in type_text
            tag = "两黄变一红" if is_second_yellow else "直红罚下"
            detail = f"🟥 {clock} [{side}] {player} 红牌（{tag}）"
            parsed.append({
                "uid": ev_id, "type": "red_card", "side_key": side_key,
                "clock": clock, "side": side, "text_cn": detail,
            })

        elif (
            ev.get("yellowCard")
            or "yellow card" in type_text
            or "yellow card" in low_raw
            or "booking" in type_text
            or "booking" in low_raw
            or "caution" in type_text
            or "caution" in low_raw
            or type_text.strip() in ("yc", "yellow")
        ):
            player = names[0] if names else "未知球员"
            detail = f"🟨 {clock} [{side}] {player} 黄牌"
            parsed.append({
                "uid": ev_id, "type": "yellow_card", "side_key": side_key,
                "clock": clock, "side": side, "text_cn": detail,
            })

        elif (
            "injury" in type_text
            or "injured" in type_text
            or "player injured" in low_raw
            or "injury stoppage" in low_raw
        ):
            player = names[0] if names else "球员待确认"
            detail = raw_text or f"{player} 受伤"
            parsed.append({
                "uid": ev_id, "type": "injury", "side_key": side_key,
                "clock": clock, "side": side, "player": player,
                "text_cn": f"🚑 {clock} [{side}] {detail}",
            })

        elif "substitution" in type_text or "replaces" in low_raw:
            sub_in, sub_out = "", ""
            m_rep = re.search(
                r"(?:\.\s*|^)([^.]+?)\s+replaces\s+([^.]+?)(?:\s+because|\s+due|\.)",
                raw_text,
                re.IGNORECASE,
            )
            if m_rep:
                sub_in = m_rep.group(1).strip()
                sub_out = m_rep.group(2).strip()
            elif len(names) >= 2:
                sub_in, sub_out = names[0], names[1]
            elif len(names) == 1:
                sub_in = names[0]

            is_injury = ("injury" in low_raw) or ("injured" in low_raw)
            if sub_in and sub_out:
                if is_injury:
                    detail = f"🚑 {clock} [{side}] {sub_out} 受伤离场，{sub_in} 替补登场"
                else:
                    detail = f"🔄 {clock} [{side}] {sub_in} 换下 {sub_out}"
            elif sub_in:
                detail = f"🔄 {clock} [{side}] 换上 {sub_in}"
            else:
                detail = f"🔄 {clock} [{side}] 人员调整"

            parsed.append({
                "uid": ev_id,
                "type": "sub",
                "side_key": side_key,
                "clock": clock,
                "side": side,
                "sub_in": sub_in,
                "sub_out": sub_out,
                "is_injury": is_injury,
                "text_cn": detail,
            })

    return parsed


def compute_incremental_proxy_xg(
    minute: int,
    stats: Dict[str, Any],
    new_events: List[Dict[str, Any]],
    prev_meta: Dict[str, Any],
    observation_interval_minutes: float = 0.0,
) -> Dict[str, Any]:
    prev_pxg_h = float(prev_meta.get("proxy_xg_h") or 0.0)
    prev_pxg_a = float(prev_meta.get("proxy_xg_a") or 0.0)

    def _counter_delta(key: str) -> Tuple[float, Optional[float], str]:
        return reconcile_cumulative_counter(stats.get(key), prev_meta.get(key))

    counter_deltas: Dict[str, float] = {}
    counter_values: Dict[str, Optional[float]] = {}
    counter_status: Dict[str, str] = {}
    for key in ("shots_h", "shots_a", "sot_h", "sot_a"):
        delta, baseline, status = _counter_delta(key)
        counter_deltas[key] = delta
        counter_values[key] = baseline
        counter_status[key] = status

    d_shots_h = counter_deltas["shots_h"]
    d_shots_a = counter_deltas["shots_a"]
    d_sot_h = counter_deltas["sot_h"]
    d_sot_a = counter_deltas["sot_a"]
    # Provider shot and SOT counters can update on different refreshes.
    # Carry unmatched SOTs forward so a later shots-counter catch-up cannot
    # count the same attempts again as non-target shots.
    prior_unpaired_sot_h = max(0.0, float(prev_meta.get("bayes_unpaired_sot_h") or 0.0))
    prior_unpaired_sot_a = max(0.0, float(prev_meta.get("bayes_unpaired_sot_a") or 0.0))
    shot_sot_h = reconcile_shot_sot_counters(d_shots_h, d_sot_h, prior_unpaired_sot_h)
    shot_sot_a = reconcile_shot_sot_counters(d_shots_a, d_sot_a, prior_unpaired_sot_a)
    d_nonsot_h = shot_sot_h["non_sot_shots"]
    d_nonsot_a = shot_sot_a["non_sot_shots"]
    unpaired_sot_h = shot_sot_h["unpaired_sot"]
    unpaired_sot_a = shot_sot_a["unpaired_sot"]

    pen_goals_h = 0
    pen_goals_a = 0
    non_pen_goals_h = 0
    non_pen_goals_a = 0
    for ev in new_events:
        if ev.get("type") != "goal" or ev.get("is_own_goal"):
            continue
        side_k = ev.get("side_key")
        if ev.get("is_penalty"):
            if side_k == "HOME":
                pen_goals_h += 1
            elif side_k == "AWAY":
                pen_goals_a += 1
        else:
            if side_k == "HOME":
                non_pen_goals_h += 1
            elif side_k == "AWAY":
                non_pen_goals_a += 1

    # Do not discount a shot merely because it occurred late: match urgency is
    # modeled in the live hazard layer, while chance evidence keeps a stable scale.
    late_factor = 1.0

    def _creation_reliability(side: str) -> float:
        shots_raw = stats.get(f"shots_{side}")
        sot_raw = stats.get(f"sot_{side}")
        has_shots = shots_raw is not None
        has_sot = sot_raw is not None
        if not has_shots and not has_sot:
            return 0.0

        completeness = 1.0 if has_shots and has_sot else 0.55
        consistency = 1.0
        try:
            shots_value = float(shots_raw) if has_shots else None
            sot_value = float(sot_raw) if has_sot else None
            if shots_value is not None and (not math.isfinite(shots_value) or shots_value < 0):
                consistency = 0.0
            if sot_value is not None and (not math.isfinite(sot_value) or sot_value < 0):
                consistency = 0.0
            if shots_value is not None and sot_value is not None and sot_value > shots_value:
                consistency = 0.50
        except (TypeError, ValueError):
            consistency = 0.0

        # Shorter intervals preserve temporal resolution; longer intervals make
        # it harder to attribute the accumulated counters to the intervening match state.
        gap = max(0.0, float(observation_interval_minutes or 0.0))
        cadence = clamp(1.0 - (gap / 30.0), 0.50, 1.0)
        return round(clamp(completeness * consistency * cadence, 0.0, 1.0), 4)

    # Reconcile both arrival orders: a late goal retracts provisional SOT
    # creation evidence; a late SOT is consumed by a goal already recorded.
    rel_h = _creation_reliability("h")
    rel_a = _creation_reliability("a")
    sot_h = reconcile_delayed_goal_sot(
        prev_meta, "h", d_sot_h, pen_goals_h + non_pen_goals_h,
        0.105 * late_factor, rel_h,
    )
    sot_a = reconcile_delayed_goal_sot(
        prev_meta, "a", d_sot_a, pen_goals_a + non_pen_goals_a,
        0.105 * late_factor, rel_a,
    )
    d_pxg_h = round(clamp(
        sot_h["new_creation_sot"] * 0.105 * late_factor + d_nonsot_h * 0.018 * late_factor,
        0.0, 2.2,
    ), 3)
    d_pxg_a = round(clamp(
        sot_a["new_creation_sot"] * 0.105 * late_factor + d_nonsot_a * 0.018 * late_factor,
        0.0, 2.2,
    ), 3)
    correction_xg_h = round(sot_h["correction_xg"], 6)
    correction_xg_a = round(sot_a["correction_xg"], 6)
    correction_weighted_h = round(sot_h["correction_weighted_xg"], 6)
    correction_weighted_a = round(sot_a["correction_weighted_xg"], 6)

    proxy_xg_h = round(clamp(prev_pxg_h + d_pxg_h - correction_xg_h, 0.0, 8.0), 3)
    proxy_xg_a = round(clamp(prev_pxg_a + d_pxg_a - correction_xg_a, 0.0, 8.0), 3)

    return {
        "d_proxy_xg_h": d_pxg_h,
        "d_proxy_xg_a": d_pxg_a,
        "d_proxy_xg_correction_h": correction_weighted_h,
        "d_proxy_xg_correction_a": correction_weighted_a,
        "proxy_xg_correction_h": correction_xg_h,
        "proxy_xg_correction_a": correction_xg_a,
        "bayes_pending_creation_sot_h": sot_h["pending_sot"],
        "bayes_pending_creation_sot_a": sot_a["pending_sot"],
        "bayes_pending_creation_xg_h": sot_h["pending_xg"],
        "bayes_pending_creation_xg_a": sot_a["pending_xg"],
        "bayes_pending_creation_weighted_xg_h": sot_h["pending_weighted_xg"],
        "bayes_pending_creation_weighted_xg_a": sot_a["pending_weighted_xg"],
        "bayes_pending_goal_count_h": sot_h["pending_goals"],
        "bayes_pending_goal_count_a": sot_a["pending_goals"],
        "bayes_unpaired_sot_h": unpaired_sot_h,
        "bayes_unpaired_sot_a": unpaired_sot_a,
        "live_counter_status": counter_status,
        **counter_values,
        "proxy_xg_h": proxy_xg_h,
        "proxy_xg_a": proxy_xg_a,
        "proxy_xg_total": round(proxy_xg_h + proxy_xg_a, 3),
        "d_finishing_sot_h": round(max(0.0, d_sot_h - pen_goals_h), 3),
        "d_finishing_sot_a": round(max(0.0, d_sot_a - pen_goals_a), 3),
        "d_non_pen_goals_h": non_pen_goals_h,
        "d_non_pen_goals_a": non_pen_goals_a,
        "d_penalty_goals_h": pen_goals_h,
        "d_penalty_goals_a": pen_goals_a,
        "creation_reliability_h": rel_h,
        "creation_reliability_a": rel_a,
        "bayes_observation_interval_minutes": round(max(0.0, float(observation_interval_minutes or 0.0)), 2),
    }

def extract_all_boxscore_stats(summary_data: Dict[str, Any], home_team_id: str) -> Dict[str, Any]:
    stats: Dict[str, Any] = {
        "poss_h": None, "poss_a": None,
        "shots_h": None, "shots_a": None,
        "sot_h": None, "sot_a": None,
        "corners_h": None, "corners_a": None,
        "saves_h": None, "saves_a": None,
        "fouls_h": None, "fouls_a": None,
        "yellow_h": None, "yellow_a": None,
        "red_h": None, "red_a": None,
        "offsides_h": None, "offsides_a": None,
        "pass_pct_h": None, "pass_pct_a": None,
        "lineup_confirmed": False,
        "home_starters": [],
        "away_starters": [],
        "home_bench": [],
        "away_bench": [],
        "espn_injuries": [],
        "espn_injury_records": [],
        "injury_data_available": False,
        "player_ids": {},
    }

    box_teams = ((summary_data.get("boxscore") or {}).get("teams")) or []
    for t_entry in box_teams:
        tid = str((t_entry.get("team") or {}).get("id") or "")
        is_home = (tid == str(home_team_id)) if (tid and home_team_id) else (t_entry.get("homeAway") == "home")
        suffix = "h" if is_home else "a"

        for st in t_entry.get("statistics") or []:
            name = str(st.get("name") or "").lower()
            val_str = str(st.get("displayValue") or "").replace("%", "").strip()
            try:
                val_num = float(val_str) if "." in val_str else int(val_str)
            except ValueError:
                continue

            if "possession" in name:
                stats[f"poss_{suffix}"] = val_num
            elif name == "totalshots" or "total shots" in name:
                stats[f"shots_{suffix}"] = val_num
            elif "shotsontarget" in name or "shots on target" in name:
                stats[f"sot_{suffix}"] = val_num
            elif "woncorners" in name or "corners" in name:
                stats[f"corners_{suffix}"] = val_num
            elif "saves" in name:
                stats[f"saves_{suffix}"] = val_num
            elif "foulscommitted" in name or "fouls" in name:
                stats[f"fouls_{suffix}"] = val_num
            elif "yellowcards" in name or "yellow cards" in name:
                stats[f"yellow_{suffix}"] = int(val_num)
            elif "redcards" in name or "red cards" in name:
                stats[f"red_{suffix}"] = int(val_num)
            elif "offsides" in name:
                stats[f"offsides_{suffix}"] = int(val_num)
            elif "passpct" in name or "pass accuracy" in name:
                stats[f"pass_pct_{suffix}"] = val_num

    rosters = summary_data.get("rosters") or []
    starter_count = 0
    for r in rosters:
        r_tid = str((r.get("team") or {}).get("id") or "")
        is_home = (r_tid == str(home_team_id)) if (r_tid and home_team_id) else (r.get("homeAway") == "home")
        starters_list: List[str] = []
        bench_list: List[str] = []
        for player in r.get("roster") or []:
            ath = player.get("athlete") or {}
            p_name = ath.get("displayName") or ath.get("shortName") or ""
            p_id = str(ath.get("id") or "")
            if p_name and p_id:
                stats["player_ids"][str(p_name).strip().lower()] = p_id
            pos = ((player.get("position") or {}).get("abbreviation")) or ""
            tag = f"{p_name}({pos})" if pos else p_name
            if player.get("starter"):
                starter_count += 1
                if p_name:
                    starters_list.append(tag)
            elif p_name:
                bench_list.append(tag)
        if is_home:
            stats["home_starters"] = starters_list[:11]
            stats["home_bench"] = bench_list[:12]
        else:
            stats["away_starters"] = starters_list[:11]
            stats["away_bench"] = bench_list[:12]

    # Confirm the official XI only when BOTH teams have a complete starting eleven.
    # A combined threshold (e.g. 11 + 9) can incorrectly mark an incomplete lineup as confirmed.
    home_starter_count = len(stats["home_starters"])
    away_starter_count = len(stats["away_starters"])
    stats["home_starter_count"] = home_starter_count
    stats["away_starter_count"] = away_starter_count
    stats["lineup_confirmed"] = (
        home_starter_count >= 11 and away_starter_count >= 11
    )

    for inj_group in summary_data.get("injuries") or []:
        if not isinstance(inj_group, dict):
            continue
        team_obj = inj_group.get("team") or {}
        if not isinstance(team_obj, dict):
            team_obj = {}
        t_name = str(
            team_obj.get("displayName") or team_obj.get("display_name")
            or inj_group.get("displayName") or inj_group.get("display_name")
            or inj_group.get("name") or ""
        ).strip()
        for item in inj_group.get("injuries") or []:
            if not isinstance(item, dict):
                continue
            athlete = item.get("athlete") or item.get("player") or {}
            if not isinstance(athlete, dict):
                athlete = {}
            ath_name = str(
                athlete.get("displayName") or athlete.get("display_name")
                or athlete.get("fullName") or athlete.get("shortName")
                or item.get("displayName") or item.get("display_name")
                or item.get("name") or ""
            ).strip()
            status_obj = item.get("status")
            if isinstance(status_obj, dict):
                st_txt = str(
                    status_obj.get("displayName") or status_obj.get("name")
                    or status_obj.get("type") or ""
                )
            else:
                fantasy = item.get("fantasy") or {}
                if not isinstance(fantasy, dict):
                    fantasy = {}
                st_txt = str(status_obj or fantasy.get("status") or "")
            if ath_name and t_name:
                stats["espn_injuries"].append(f"{t_name}: {ath_name} ({st_txt})")
                stats["espn_injury_records"].append({
                    "team_name": t_name,
                    "athlete_name": ath_name,
                    "athlete_id": str(
                        athlete.get("id") or item.get("athleteId")
                        or item.get("athlete_id") or ""
                    ).strip(),
                    "position": (
                        (athlete.get("position") or {}).get("abbreviation")
                        if isinstance(athlete.get("position"), dict)
                        else athlete.get("position")
                    ),
                    "status": st_txt,
                    "injury_type": (
                        (item.get("type") or {}).get("description")
                        if isinstance(item.get("type"), dict) else item.get("type")
                    ),
                    "details": str(item.get("details") or item.get("detail") or item.get("location") or ""),
                    "date": item.get("date"),
                    "source": "espn_match_summary",
                })

    stats["injury_data_available"] = bool(stats["espn_injury_records"])
    return stats


def _clean_player_key(name_with_pos: str) -> str:
    return re.sub(r"\([^)]*\)", "", str(name_with_pos or "")).strip().lower()


def _extract_pos_from_tag(name_with_pos: str) -> str:
    m = re.search(r"\(([^)]+)\)", str(name_with_pos or ""))
    return (m.group(1) if m else "MF").strip().upper()


def compute_team_lineup_rotation(
    team_name: str,
    current_starters: List[str],
    current_match_id: str,
    current_match_date: str,
    existing_matches: Dict[str, dict],
    existing_snaps: Dict[str, List[dict]],
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "has_prev": False,
        "prev_opponent": "",
        "prev_score": "",
        "prev_starters": [],
        "rotated_count": None,
        "retained_count": None,
        "in_players": [],
        "out_players": [],
        "frequent_starters": [],
        "frequent_starter_tags": [],
        "summary_text": "暂无上一场首发记录可对比",
    }
    if not team_name:
        return result

    cur_dt = _parse_iso_utc(current_match_date, datetime.now(timezone.utc) + timedelta(days=365))

    candidate_matches: List[Tuple[datetime, dict]] = []
    t_low = team_name.strip().lower()

    for mid, m_row in existing_matches.items():
        if mid == current_match_id:
            continue
        h_low = str(m_row.get("home_team") or "").strip().lower()
        a_low = str(m_row.get("away_team") or "").strip().lower()
        if t_low != h_low and t_low != a_low:
            continue

        m_date_raw = m_row.get("match_date")
        if not m_date_raw:
            continue
        m_dt = _parse_iso_utc(str(m_date_raw))

        if m_dt < cur_dt:
            candidate_matches.append((m_dt, m_row))

    candidate_matches.sort(key=lambda x: x[0], reverse=True)

    starter_freq: Dict[str, int] = {}
    starter_tag_freq: Dict[str, Dict[str, int]] = {}
    sampled_lineups = 0

    for _, prev_m in candidate_matches[:6]:
        prev_mid = prev_m["match_id"]
        snaps = existing_snaps.get(prev_mid) or []
        is_prev_home = str(prev_m.get("home_team") or "").strip().lower() == t_low
        prev_starters: List[str] = []

        for s in reversed(snaps):
            meta = (s.get("top_scores") or {}).get("_dfis_meta") or {}
            st_list = meta.get("home_starters") if is_prev_home else meta.get("away_starters")
            if isinstance(st_list, list) and len(st_list) >= 8:
                prev_starters = st_list[:11]
                break

        if prev_starters:
            sampled_lineups += 1
            for p_tag in prev_starters:
                pk = _clean_player_key(p_tag)
                if pk:
                    starter_freq[pk] = starter_freq.get(pk, 0) + 1
                    tag_counts = starter_tag_freq.setdefault(pk, {})
                    tag_counts[str(p_tag).strip()] = tag_counts.get(str(p_tag).strip(), 0) + 1

            if not result["has_prev"]:
                prev_opp = prev_m.get("away_team") if is_prev_home else prev_m.get("home_team")
                prev_sc = f"{prev_m.get('home_score', 0)}-{prev_m.get('away_score', 0)}"
                result["has_prev"] = True
                result["prev_opponent"] = str(prev_opp or "")
                result["prev_score"] = prev_sc
                result["prev_starters"] = prev_starters

                if current_starters and len(current_starters) >= 8:
                    prev_map = {_clean_player_key(p): p for p in prev_starters}
                    curr_map = {_clean_player_key(p): p for p in current_starters}

                    retained_keys = set(prev_map.keys()) & set(curr_map.keys())
                    in_keys = [k for k in curr_map.keys() if k not in prev_map]
                    out_keys = [k for k in prev_map.keys() if k not in curr_map]

                    retained_cnt = len(retained_keys)
                    rotated_cnt = max(0, len(current_starters) - retained_cnt)

                    result["retained_count"] = retained_cnt
                    result["rotated_count"] = rotated_cnt
                    result["in_players"] = [curr_map[k] for k in in_keys]
                    result["out_players"] = [prev_map[k] for k in out_keys]

                    in_str = "、".join(result["in_players"][:6]) or "无"
                    out_str = "、".join(result["out_players"][:6]) or "无"
                    result["summary_text"] = (
                        f"对比上一场（对阵 {prev_opp}，比分 {prev_sc}）："
                        f"保留 {retained_cnt} 名首发，轮换调整 {rotated_cnt} 人。"
                        f"新进首发：{in_str}；撤下/轮休：{out_str}"
                    )
                else:
                    result["summary_text"] = (
                        f"上一场（对阵 {prev_opp}，比分 {prev_sc}）首发为：{'、'.join(prev_starters)}"
                    )

    if sampled_lineups >= 2:
        threshold = max(2, math.ceil(sampled_lineups * 0.6))
        frequent_keys = [
            k for k, cnt in sorted(starter_freq.items(), key=lambda item: (-item[1], item[0]))
            if cnt >= threshold
        ]
        result["frequent_starters"] = frequent_keys
        result["frequent_starter_tags"] = [
            max(starter_tag_freq.get(k, {k: 1}).items(), key=lambda item: item[1])[0]
            for k in frequent_keys
        ]

    return result


def _espn_flatten_player_stats(payload: Any) -> Dict[str, float]:
    """Flatten ESPN Core v2 stats, including keyed arrays and nested categories.

    ESPN soccer may expose stats as name/value objects, keyed primitive arrays,
    or category -> stats structures. Preserve only numeric observations.
    """
    out: Dict[str, float] = {}
    ignored = {
        "id", "uid", "guid", "href", "displayvalue", "description",
        "shortdescription", "abbreviation", "rank", "type", "season",
        "team", "athlete", "league", "event", "labels", "names", "keys",
    }

    def put(name: Any, value: Any) -> None:
        if name is None or value is None:
            return
        key = re.sub(r"[^a-z0-9]+", "", str(name).lower())
        raw = str(value).replace(",", "").replace("%", "").replace("′", "").replace("'", "").strip()
        if not key or raw in ("", "--", "-"):
            return
        try:
            number = float(raw)
            if math.isfinite(number):
                out[key] = number
        except (TypeError, ValueError):
            return

    def walk(node: Any, inherited_keys: Optional[List[Any]] = None) -> None:
        if isinstance(node, dict):
            name = node.get("name") or node.get("displayName") or node.get("key") or node.get("abbreviation") or node.get("label")
            value = node.get("value")
            if value is None:
                value = node.get("displayValue")
            put(name, value)

            node_keys = node.get("keys") or node.get("names") or node.get("labels") or inherited_keys or []
            for key, child in node.items():
                norm = re.sub(r"[^a-z0-9]+", "", str(key).lower())
                if norm in ignored or key.startswith("$"):
                    continue
                if isinstance(child, (str, int, float)) and not isinstance(child, bool):
                    put(key, child)
                elif isinstance(child, (dict, list)):
                    walk(child, node_keys if isinstance(node_keys, list) else inherited_keys)
            # Some ESPN payloads pair keys with a primitive stats array.
            stats = node.get("stats")
            keys = node.get("keys") or node.get("names") or node.get("labels") or []
            if isinstance(stats, list) and keys and all(not isinstance(x, (dict, list)) for x in stats):
                for stat_key, stat_value in zip(keys, stats):
                    put(stat_key, stat_value)
        elif isinstance(node, list):
            if inherited_keys and node and all(not isinstance(x, (dict, list)) for x in node):
                for stat_key, stat_value in zip(inherited_keys, node):
                    put(stat_key, stat_value)
            else:
                for item in node:
                    walk(item, inherited_keys)

    walk(payload)
    return out


def _player_metric_value(stats: Dict[str, float], *aliases: str) -> Optional[float]:
    for alias in aliases:
        key = re.sub(r"[^a-z0-9]+", "", alias.lower())
        if key in stats:
            return max(0.0, float(stats[key]))
    return None


def _player_score_from_rate(value: Optional[float], reference: float) -> Optional[float]:
    if value is None:
        return None
    return clamp(0.72 + 0.28 * (value / max(0.05, reference)), 0.48, 1.42)


def _build_player_performance_profile(raw_stats: Dict[str, float]) -> Optional[Dict[str, Any]]:
    """Create conservative position-neutral indicators from available season totals."""
    minutes = _player_metric_value(raw_stats, "minutes", "minutes played", "mins")
    appearances = _player_metric_value(raw_stats, "appearances", "games played", "matches played")
    if minutes is None or minutes < 1:
        minutes = max(1.0, (appearances or 1.0) * 75.0)
    scale = 90.0 / minutes

    def rate(*keys: str) -> Optional[float]:
        value = _player_metric_value(raw_stats, *keys)
        return None if value is None else value * scale

    goals = rate("goals", "total goals")
    assists = rate("assists", "total assists")
    shots = rate("total shots", "shots", "shots total")
    shots_on_target = rate("shots on target", "shots on goal", "shotsontarget")
    key_passes = rate("key passes", "chances created", "goal creating actions")
    tackles = rate("tackles", "total tackles", "won tackles", "tackles won", "effective tackles", "TKL")
    interceptions = rate("interceptions", "total interceptions", "INT")
    clearances = rate("clearances", "total clearances", "effective clearance", "CLR")
    blocks = rate("blocked shots", "shots blocked", "blocks", "BLK")
    progressive_passes = rate("progressive passes")
    progressive_carries = rate("progressive carries")
    successful_dribbles = rate("successful dribbles", "dribbles completed")
    passes_completed = rate("passes completed", "accurate passes")

    saves = rate("saves", "goalkeeper saves")
    save_pct = _player_metric_value(raw_stats, "save percentage", "save pct", "saves percentage")
    clean_sheets = rate("clean sheets")
    goals_against = rate("goals against", "goals conceded")
    available = [v for v in (
        goals, assists, shots, shots_on_target, key_passes, tackles,
        interceptions, clearances, blocks, progressive_passes,
        progressive_carries, successful_dribbles, passes_completed,
        saves, save_pct, clean_sheets, goals_against,
    ) if v is not None]
    if not available:
        return None

    def weighted_score(parts: List[Tuple[Optional[float], float, float]]) -> Optional[float]:
        usable = [(v, w, ref) for v, w, ref in parts if v is not None]
        if not usable:
            return None
        total_w = sum(w for _, w, _ in usable)
        return sum((_player_score_from_rate(v, ref) or 0.72) * w for v, w, ref in usable) / total_w

    attack = weighted_score([
        (goals, 0.34, 0.35), (shots, 0.28, 2.8),
        (shots_on_target, 0.20, 1.0), (assists, 0.18, 0.20),
    ])
    creation = weighted_score([
        (assists, 0.28, 0.20), (key_passes, 0.42, 1.25),
        (progressive_passes, 0.18, 4.0), (successful_dribbles, 0.12, 1.2),
    ])
    defense = weighted_score([
        (tackles, 0.28, 1.7), (interceptions, 0.25, 1.0),
        (clearances, 0.30, 2.5), (blocks, 0.17, 0.45),
    ])
    progression = weighted_score([
        (progressive_passes, 0.36, 4.0), (progressive_carries, 0.28, 1.5),
        (successful_dribbles, 0.20, 1.2), (passes_completed, 0.16, 42.0),
    ])
    shot_conversion = (
        clamp((goals or 0.0) / max(0.08, shots or 0.0), 0.0, 0.65)
        if shots is not None else None
    )
    finishing = weighted_score([
        (goals, 0.50, 0.35), (shots_on_target, 0.25, 1.0),
        (shot_conversion, 0.25, 0.12),
    ])
    save_pct_rate = (save_pct / 100.0) if save_pct is not None and save_pct > 1.0 else save_pct
    goalkeeping = weighted_score([
        (saves, 0.40, 3.0), (save_pct_rate, 0.35, 0.70),
        (clean_sheets, 0.15, 0.30),
        (None if goals_against is None else max(0.0, 1.0 - goals_against), 0.10, 0.50),
    ])
    sample_minutes = _player_metric_value(raw_stats, "minutes", "minutes played", "mins") or 0.0
    reliability = clamp(sample_minutes / (sample_minutes + 900.0), 0.12, 0.82)
    return {
        "attack": attack, "creation": creation, "defense": defense,
        "progression": progression, "finishing": finishing,
        "goalkeeping": goalkeeping,
        "reliability": reliability, "minutes": sample_minutes,
        "appearances": appearances or 0.0,
        "source": "espn_athlete_statistics",
        "stat_fields": len(available),
    }


async def fetch_espn_player_profiles(
    client: httpx.AsyncClient,
    league_slug: str,
    summary_data: Dict[str, Any],
    box_stats: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Fetch available ESPN athlete statistics; missing players use position fallbacks."""
    if not league_slug or league_slug == "db_fallback":
        return {}
    athletes: Dict[str, str] = {}
    for roster in summary_data.get("rosters") or []:
        for entry in roster.get("roster") or []:
            athlete = entry.get("athlete") or {}
            athlete_id = str(athlete.get("id") or "").strip()
            name = str(athlete.get("displayName") or athlete.get("shortName") or "").strip()
            if athlete_id and name:
                athletes[name.lower()] = athlete_id
    for name, athlete_id in (box_stats.get("player_ids") or {}).items():
        if athlete_id:
            athletes[str(name).lower()] = str(athlete_id)

    now = datetime.now(timezone.utc)
    result: Dict[str, Dict[str, Any]] = {}
    semaphore = asyncio.Semaphore(6)

    async def fetch_team_roster(team_id: str) -> None:
        cache_key = f"{league_slug}:{team_id}"
        cached_roster = _TEAM_ROSTER_CACHE.get(cache_key)
        if cached_roster and now - cached_roster[0] < _PLAYER_PROFILE_CACHE_TTL:
            athletes.update(cached_roster[1])
            return
        try:
            url = f"{ESPN_BASE}/{league_slug}/teams/{team_id}/roster"
            response = await client.get(url, timeout=6.0, headers=ESPN_HEADERS)
            if response.status_code != 200:
                return
            found: Dict[str, str] = {}
            def collect(node: Any) -> None:
                if isinstance(node, dict):
                    athlete_id = str(node.get("id") or "").strip()
                    name = str(node.get("displayName") or node.get("fullName") or node.get("shortName") or "").strip()
                    if athlete_id and name:
                        found[name.lower()] = athlete_id
                    for child in node.values():
                        collect(child)
                elif isinstance(node, list):
                    for child in node:
                        collect(child)
            collect(response.json())
            if found:
                _TEAM_ROSTER_CACHE[cache_key] = (now, found)
                athletes.update(found)
        except Exception:
            return

    team_ids = [str(x) for x in (box_stats.get("team_ids") or []) if str(x).strip()]
    if team_ids:
        await asyncio.gather(*(fetch_team_roster(team_id) for team_id in dict.fromkeys(team_ids)))
    # Team roster can contain the whole squad. Fetch statistics only for players
    # involved in this match, keeping first-run request volume bounded.
    target_names = {
        _clean_player_key(name)
        for name in (
            list(box_stats.get("home_starters") or []) + list(box_stats.get("away_starters") or [])
            + list(box_stats.get("home_bench") or []) + list(box_stats.get("away_bench") or [])
        )
    }
    if target_names:
        athletes = {
            name: athlete_id for name, athlete_id in athletes.items()
            if _clean_player_key(name) in target_names
        }

    async def _fetch_one_uncached(
        name: str, athlete_id: str, cache_key: str
    ) -> None:

        # Durable season-profile cache survives Render restarts. These rows are
        # explicitly season-level and are never mixed into match-level archives.
        profile_version = "espn_player_profile_defense_merge_v2"
        season = now.year
        try:
            db_url = (
                f"{SUPABASE_URL}/rest/v1/player_profile_archive"
                f"?select=profile_data,collected_at&league_slug=eq.{urllib.parse.quote(league_slug, safe='')}"
                f"&athlete_id=eq.{urllib.parse.quote(athlete_id, safe='')}"
                f"&season=eq.{season}&granularity=eq.season"
                f"&profile_version=eq.{profile_version}&limit=1"
            )
            db_resp = await client.get(db_url, timeout=5.0, headers=supa_headers())
            if db_resp.status_code == 200 and db_resp.json():
                saved = db_resp.json()[0]
                collected_at = _parse_iso_utc(str(saved.get("collected_at") or ""), fallback=now)
                if now - collected_at < timedelta(hours=24):
                    saved_profile = dict(saved.get("profile_data") or {})
                    if saved_profile:
                        saved_profile.setdefault("athlete_id", athlete_id)
                        _PLAYER_PROFILE_CACHE[cache_key] = (now, saved_profile)
                        result[name] = saved_profile
                        return
        except Exception:
            pass

        base = f"https://sports.core.api.espn.com/v2/sports/soccer/leagues/{league_slug}/athletes/{athlete_id}"
        current_season = now.year
        urls = [
            (f"{base}/statistics", "core_v2_career_fallback"),
            (f"https://site.web.api.espn.com/apis/common/v3/sports/soccer/{league_slug}/athletes/{athlete_id}/stats", "common_v3_fallback"),
            (f"{base}/statistics?season={current_season}", "core_v2_current_season"),
            (f"{base}/statisticslog", "core_v2_statisticslog"),
        ]
        combined: Dict[str, float] = {}
        successful_sources: List[str] = []
        failed_sources: List[str] = []
        async with semaphore:
            # Do not stop after the first non-empty response: defensive stats can
            # be present in a different split/category or season response.
            for url, source_name in urls:
                try:
                    response = await client.get(url, timeout=6.0, headers=ESPN_HEADERS)
                    if response.status_code != 200:
                        failed_sources.append(f"{source_name}:{response.status_code}")
                        continue
                    payload = response.json()
                    if source_name == "core_v2_statisticslog":
                        # This endpoint is a log/index, not a season-total row.
                        # Keep its availability in provenance, but never flatten
                        # multiple match entries into one synthetic season total.
                        successful_sources.append(source_name)
                        continue
                    flattened = _espn_flatten_player_stats(payload)
                    if flattened:
                        combined.update(flattened)
                        successful_sources.append(source_name)
                    else:
                        failed_sources.append(f"{source_name}:empty_parse")
                except Exception as exc:
                    failed_sources.append(f"{source_name}:{type(exc).__name__}")
                    continue

        profile = _build_player_performance_profile(combined)
        if profile:
            profile["athlete_id"] = athlete_id
            profile["player_name"] = name
            defensive_keys = {
                "tackles", "totaltackles", "wontackles", "tackleswon",
                "interceptions", "totalinterceptions", "clearances",
                "totalclearances", "effectiveclearance", "blockedshots", "blocks",
            }
            profile["defensive_source_fields"] = sorted(defensive_keys.intersection(combined))
            profile["defensive_data_available"] = bool(profile["defensive_source_fields"])
            profile["source"] = "espn_core_v2_multi_endpoint"
            profile["source_endpoints"] = successful_sources
            profile["source_failures"] = failed_sources
            profile["profile_version"] = profile_version
            _PLAYER_PROFILE_CACHE[cache_key] = (now, profile)
            result[name] = profile
            try:
                archive_row = {
                    "league_slug": league_slug,
                    "athlete_id": athlete_id,
                    "player_name": name,
                    "season": season,
                    "granularity": "season",
                    "source": "espn_core_v2_multi_endpoint",
                    "profile_version": profile_version,
                    "profile_data": profile,
                    "source_endpoints": successful_sources,
                    "source_failures": failed_sources,
                    "collected_at": now.isoformat(),
                    "updated_at": now.isoformat(),
                }
                archive_headers = dict(supa_headers())
                archive_headers["Prefer"] = "resolution=merge-duplicates,return=minimal"
                await client.post(
                    f"{SUPABASE_URL}/rest/v1/player_profile_archive?on_conflict=league_slug,athlete_id,season,granularity,profile_version",
                    headers=archive_headers,
                    json=[archive_row],
                    timeout=6.0,
                )
            except Exception:
                pass


    async def fetch_one(name: str, athlete_id: str) -> None:
        # A player may appear in several fixtures processed concurrently. Lock
        # by league + ESPN athlete ID, then re-check both caches after acquiring
        # the lock so only one worker performs the durable lookup.
        cache_key = f"{league_slug}:{athlete_id}:defense-merge-v2"
        lock = _PLAYER_PROFILE_FETCH_LOCKS.setdefault(cache_key, asyncio.Lock())
        async with lock:
            check_now = datetime.now(timezone.utc)
            cached = _PLAYER_PROFILE_CACHE.get(cache_key)
            if cached and check_now - cached[0] < _PLAYER_PROFILE_CACHE_TTL:
                cached_profile = dict(cached[1])
                cached_profile.setdefault("athlete_id", athlete_id)
                result[name] = cached_profile
                return

            negative_until = _PLAYER_PROFILE_NEGATIVE_CACHE.get(cache_key)
            if negative_until and negative_until > check_now:
                return
            _PLAYER_PROFILE_NEGATIVE_CACHE.pop(cache_key, None)

            try:
                await _fetch_one_uncached(name, athlete_id, cache_key)
            finally:
                # Missing or temporarily unavailable profiles are rechecked
                # after six hours, not on every later fixture that uses the
                # same player. Successful profiles remain in the 18h cache.
                cached_after = _PLAYER_PROFILE_CACHE.get(cache_key)
                completed_at = datetime.now(timezone.utc)
                if cached_after and completed_at - cached_after[0] < _PLAYER_PROFILE_CACHE_TTL:
                    _PLAYER_PROFILE_NEGATIVE_CACHE.pop(cache_key, None)
                else:
                    _PLAYER_PROFILE_NEGATIVE_CACHE[cache_key] = (
                        completed_at + _PLAYER_PROFILE_NEGATIVE_CACHE_TTL
                    )

    await asyncio.gather(*(fetch_one(name, athlete_id) for name, athlete_id in athletes.items()))
    return result


def build_player_profile(
    raw_tag: str,
    frequent_starters: List[str],
    team_rating: Optional[Dict[str, Any]] = None,
    player_data: Optional[Dict[str, Any]] = None,
) -> PlayerProfile:
    """Build a position-aware player prior and shrink observed form by reliability."""
    key = _clean_player_key(raw_tag)
    data = player_data or {}
    raw_pos = _extract_pos_from_tag(raw_tag)
    # Names in current lineups often have no embedded position (default MF).
    # In that case use the provider position retained in the archived player row.
    if raw_pos in ("", "MF", "SUB") and data.get("position"):
        raw_pos = str(data.get("position") or "").strip().upper()
    code = re.sub(r"[^A-Z-]", "", str(raw_pos or "").upper())
    if code in ("G", "GK", "GOALKEEPER") or code.startswith(("GK-", "G-")):
        pos = "GK"
    elif (
        code in ("F", "FW", "ST", "CF", "LW", "RW", "RF", "LF", "SS")
        or code.startswith(("ST-", "CF-", "FW-", "LW-", "RW-", "RF-", "LF-", "SS-"))
    ):
        pos = "FW"
    elif (
        code in ("CB", "CD", "DF", "LB", "RB", "LWB", "RWB", "D", "WB")
        or code.startswith(("CB-", "CD-", "LB-", "RB-", "LWB-", "RWB-", "DF-"))
    ):
        pos = "CB"
    elif code in ("AM", "CAM", "LAM", "RAM") or code.startswith(("AM-", "CAM-", "LAM-", "RAM-")):
        pos = "AM"
    elif code in ("DM", "CDM", "LDM", "RDM") or code.startswith(("DM-", "CDM-", "LDM-", "RDM-")):
        pos = "DM"
    else:
        pos = "MF"

    is_freq = key in set(frequent_starters or [])
    core_tier = 1.08 if is_freq else 0.98

    if pos == "FW":
        profile = PlayerProfile(
            name=raw_tag, pos=pos, attack=0.82, defense=0.48, creation=0.74,
            finishing=0.82, progression=0.72, core_tier=core_tier,
        )
    elif pos == "GK":
        profile = PlayerProfile(
            name=raw_tag, pos=pos, attack=0.40, defense=0.88, creation=0.54,
            finishing=0.35, progression=0.50, core_tier=core_tier,
        )
    elif pos == "CB":
        profile = PlayerProfile(
            name=raw_tag, pos=pos, attack=0.58, defense=0.84, creation=0.62,
            finishing=0.48, progression=0.70, core_tier=core_tier,
        )
    elif pos == "AM":
        profile = PlayerProfile(
            name=raw_tag, pos=pos, attack=0.76, defense=0.60, creation=0.92,
            finishing=0.68, progression=0.92, core_tier=core_tier,
        )
    elif pos == "DM":
        profile = PlayerProfile(
            name=raw_tag, pos=pos, attack=0.62, defense=0.82, creation=0.78,
            finishing=0.52, progression=0.85, core_tier=core_tier,
        )
    else:
        profile = PlayerProfile(
            name=raw_tag, pos=pos, attack=0.70, defense=0.70, creation=0.80,
            finishing=0.65, progression=0.80, core_tier=core_tier,
        )

    reliability = clamp(float(data.get("reliability") or 0.0), 0.0, 0.82)
    dimension_reliability = data.get("dimension_reliability") or {}
    if pos == "GK" and data.get("goalkeeping") is not None:
        goalkeeping_reliability = clamp(
            float(dimension_reliability.get("goalkeeping", reliability)), 0.0, 0.82
        )
        profile.defense = round(clamp(
            profile.defense + goalkeeping_reliability * (float(data["goalkeeping"]) - 0.72), 0.35, 1.45
        ), 4)
    for field_name in ("attack", "defense", "creation", "finishing", "progression"):
        measured = data.get(field_name)
        if measured is not None:
            field_reliability = clamp(
                float(dimension_reliability.get(field_name, reliability)), 0.0, 0.82
            )
            baseline = float(getattr(profile, field_name))
            setattr(profile, field_name, round(
                clamp(baseline + field_reliability * (float(measured) - 0.72), 0.35, 1.45), 4
            ))
    return profile

def _event_clock_to_minute(clock_value: Any, default_minute: int) -> float:
    """Convert ESPN clocks such as 67', 45+2' or 90+4' to elapsed minutes."""
    raw = str(clock_value or "").strip()
    match = re.search(r"(\d+)(?:\+(\d+))?", raw)
    if not match:
        return float(clamp(default_minute, 0, 110))
    base_min = int(match.group(1))
    extra_min = int(match.group(2) or 0)
    return float(clamp(base_min + extra_min, 0, 110))


def calculate_live_lineup_strength(
    starters: List[str],
    bench: List[str],
    all_events: List[Dict[str, Any]],
    side_key: str,
    minute: int,
    rotated_count: Optional[int],
    frequent_starters: Optional[List[str]] = None,
    team_rating: Optional[Dict[str, Any]] = None,
    prev_strength_index: Optional[float] = None,
    frequent_starter_tags: Optional[List[str]] = None,
    player_profiles: Optional[Dict[str, Dict[str, Any]]] = None,
) -> LineupStrengthReport:
    freq_list = frequent_starters or []
    profile_map = player_profiles or {}

    def _player_data(raw_name: str) -> Optional[Dict[str, Any]]:
        clean_name = _clean_player_key(raw_name)
        raw_lower = str(raw_name or "").strip().lower()
        # ESPN season profiles use lowercase display names, while archived
        # match profiles use a compact alphanumeric key. Support both forms
        # so previously learned player evidence actually reaches the XI model.
        compact_name = re.sub(r"[^a-z0-9]+", "", clean_name.casefold())
        return (
            profile_map.get(clean_name)
            or profile_map.get(raw_lower)
            or profile_map.get(compact_name)
        )
    if not starters and not bench:
        conf = DataConfidence.MISSING.value
        base_str = clamp(1.0 - (0.018 * float(rotated_count or 0)), 0.78, 1.03)
        delta = round(base_str - (prev_strength_index if prev_strength_index is not None else base_str), 4)
        return LineupStrengthReport(
            strength_index=round(base_str, 4),
            delta_from_baseline=delta,
            confidence=conf,
            note="无官方名单，按轮换数量估计",
        )

    starter_profiles = [build_player_profile(p, freq_list, team_rating, _player_data(p)) for p in starters[:11]]
    bench_profiles = [build_player_profile(p, freq_list, team_rating, _player_data(p)) for p in bench[:12]]
    bench_map = {_clean_player_key(p.name): p for p in bench_profiles}

    # 以最近多场高频首发构造“正常主力 XI”，而不是把当前首发直接当作基准。
    historical_tags = list(frequent_starter_tags or [])
    if not historical_tags and freq_list:
        historical_tags = list(freq_list)
    full_xi: List[PlayerProfile] = []
    full_keys = set()
    for raw_tag in historical_tags:
        key = _clean_player_key(raw_tag)
        if key and key not in full_keys and len(full_xi) < 11:
            full_xi.append(build_player_profile(raw_tag, freq_list, team_rating, _player_data(raw_tag)))
            full_keys.add(key)

    if full_xi:
        # 历史样本不足 11 人时，用当前名单补齐；优先当前首发，再用替补席。
        for raw_tag in list(starters[:11]) + list(bench[:12]):
            key = _clean_player_key(raw_tag)
            if key and key not in full_keys and len(full_xi) < 11:
                full_xi.append(build_player_profile(raw_tag, freq_list, team_rating))
                full_keys.add(key)
    else:
        # 没有足够历史阵容时不臆造“常规主力”，以当前首发为中性基准。
        full_xi = list(starter_profiles)

    def _xi_score(xi: List[PlayerProfile], role_mode: str, apply_fitness: bool) -> float:
        if not xi:
            return 0.72
        tot_w = 0.0
        weighted_sum = 0.0
        for p in xi:
            w = 1.08 if p.core_tier > 1.02 else 1.0
            # composite_score 已经包含 fitness；此处不再重复乘一次体能，避免双重惩罚。
            s = p.composite_score(role_mode)
            weighted_sum += w * s
            tot_w += w
        return weighted_sum / max(0.01, tot_w)

    def _absolute_xi_quality(role_mode: str) -> Tuple[float, float, int]:
        """Estimate cross-team XI quality from observed player profiles only.

        Missing players are neutral, not weak. Player scores are normalized by
        role-specific references upstream and shrunk toward neutral according
        to profile coverage and sample reliability before reaching lambda.
        """
        if role_mode == "attack":
            dimensions = (
                ("attack", 0.34), ("finishing", 0.30),
                ("creation", 0.22), ("progression", 0.14),
            )
            position_weights = {
                "FW": 1.20, "AM": 1.15, "MF": 1.00,
                "DM": 0.90, "CB": 0.70, "GK": 0.20,
            }
        else:
            dimensions = (
                ("defense", 0.60), ("progression", 0.20),
                ("creation", 0.10), ("attack", 0.10),
            )
            position_weights = {
                "GK": 1.30, "CB": 1.20, "DM": 1.10,
                "MF": 1.00, "AM": 0.90, "FW": 0.75,
            }

        player_scores: List[Tuple[float, float, float]] = []
        for player in starter_profiles:
            data = _player_data(player.name)
            if not isinstance(data, dict):
                continue

            # Goalkeepers are assessed with goalkeeper-specific evidence, not
            # outfield defensive volume such as clearances or tackles.
            candidates = (
                (("goalkeeping", 1.0),)
                if role_mode == "defense" and player.pos == "GK"
                else dimensions
            )
            usable: List[Tuple[float, float, float]] = []
            dimension_reliability = data.get("dimension_reliability") or {}
            base_reliability = clamp(float(data.get("reliability") or 0.0), 0.0, 0.82)
            for dimension, weight in candidates:
                raw_value = data.get(dimension)
                if raw_value is None:
                    continue
                try:
                    value = float(raw_value)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(value):
                    continue
                try:
                    reliability = float(dimension_reliability.get(dimension, base_reliability))
                except (TypeError, ValueError):
                    reliability = base_reliability
                reliability = clamp(reliability, 0.0, 0.82)
                if reliability <= 0.0:
                    continue
                usable.append((value, weight, reliability))

            if not usable:
                continue
            total_dimension_weight = sum(item[1] for item in usable)
            player_score = sum(value * weight for value, weight, _ in usable) / total_dimension_weight
            player_reliability = sum(rel * weight for _, weight, rel in usable) / total_dimension_weight
            if player_reliability <= 0.0:
                continue
            position_weight = position_weights.get(player.pos, 1.0)
            player_scores.append((player_score, position_weight, player_reliability))

        player_count = len(player_scores)
        if player_count < 3:
            return 1.0, 0.0, player_count

        total_position_weight = sum(weight for _, weight, _ in player_scores)
        raw_mean = (
            sum(score * weight for score, weight, _ in player_scores)
            / max(0.01, total_position_weight)
        )
        mean_reliability = (
            sum(reliability * weight for _, weight, reliability in player_scores)
            / max(0.01, total_position_weight)
        )
        # Eight evidenced starters are sufficient for strong coverage; sparse
        # profiles retain a proportionally smaller influence.
        coverage = min(1.0, player_count / 8.0)
        confidence = min(0.70, 0.70 * coverage * min(1.0, mean_reliability / 0.60))
        raw_index = clamp(raw_mean / 0.72, 0.80, 1.20)
        effective_index = clamp(1.0 + confidence * (raw_index - 1.0), 0.85, 1.15)
        return round(effective_index, 4), round(confidence, 4), player_count

    absolute_attack_index, absolute_attack_confidence, absolute_attack_players = (
        _absolute_xi_quality("attack")
    )
    absolute_defense_index, absolute_defense_confidence, absolute_defense_players = (
        _absolute_xi_quality("defense")
    )

    full_ref = max(0.35, _xi_score(full_xi, "balanced", apply_fitness=False))
    initial_xi_score = _xi_score(starter_profiles, "balanced", apply_fitness=False)
    prematch_lineup_factor = clamp(initial_xi_score / full_ref, 0.76, 1.08)

    active_xi: List[PlayerProfile] = []
    for p in starter_profiles:
        active = PlayerProfile(
            name=p.name, pos=p.pos, attack=p.attack, defense=p.defense,
            creation=p.creation, finishing=p.finishing, progression=p.progression,
            fitness=1.0, position_fit=p.position_fit, core_tier=p.core_tier,
        )
        active.entry_minute = 0.0
        active_xi.append(active)

    key_in_count = 0
    unmatched_sub_count = 0
    for ev in sorted(all_events, key=lambda item: _event_clock_to_minute(item.get("clock"), minute)):
        if ev.get("type") != "sub" or ev.get("side_key") != side_key:
            continue
        out_raw = str(ev.get("sub_out") or "").strip()
        in_raw = str(ev.get("sub_in") or "").strip()
        out_k = _clean_player_key(out_raw)
        in_k = _clean_player_key(in_raw)
        if not in_k:
            unmatched_sub_count += 1
            continue

        event_minute = _event_clock_to_minute(ev.get("clock"), minute)
        incoming = bench_map.get(in_k) or build_player_profile(in_raw, freq_list, team_rating, _player_data(in_raw))
        is_key_in = (in_k in set(freq_list)) or (incoming.core_tier > 1.02)
        if is_key_in:
            key_in_count += 1
        fresh_incoming = PlayerProfile(
            name=incoming.name,
            pos=incoming.pos,
            attack=incoming.attack,
            defense=incoming.defense,
            creation=incoming.creation,
            finishing=incoming.finishing,
            progression=incoming.progression,
            fitness=0.98,
            position_fit=incoming.position_fit,
            core_tier=max(incoming.core_tier, 1.08 if is_key_in else incoming.core_tier),
        )
        fresh_incoming.entry_minute = event_minute

        replaced_idx = next(
            (idx for idx, ap in enumerate(active_xi)
             if out_k and _clean_player_key(ap.name) == out_k),
            None,
        )
        # 缺少或无法匹配下场球员时不猜测替换对象，避免把错误球员移出场。
        if replaced_idx is None:
            unmatched_sub_count += 1
            continue
        active_xi[replaced_idx] = fresh_incoming

    eff_min = max(0.0, min(110.0, float(minute)))
    for ap in active_xi:
        played_minutes = max(0.0, eff_min - float(getattr(ap, "entry_minute", 0.0)))
        fatigue_drop = max(0.0, (played_minutes - 35.0) / 55.0) * (0.14 if ap.core_tier > 1.02 else 0.11)
        ap.fitness = clamp(1.0 - fatigue_drop, 0.76, 1.0)

    cur_bal = _xi_score(active_xi, "balanced", apply_fitness=True)
    live_strength_index = round(clamp(cur_bal / full_ref, 0.72, 1.12), 4)

    baseline_ref = prev_strength_index if prev_strength_index is not None else prematch_lineup_factor
    delta_l = round(clamp(live_strength_index - baseline_ref, -0.25, 0.25), 4)

    atk_idx = round(clamp(_xi_score(active_xi, "attack", True) / max(0.35, _xi_score(full_xi, "attack", False)), 0.75, 1.15), 3)
    cre_idx = round(clamp(_xi_score(active_xi, "creation", True) / max(0.35, _xi_score(full_xi, "creation", False)), 0.75, 1.15), 3)
    fin_idx = round(clamp(_xi_score(active_xi, "finishing", True) / max(0.35, _xi_score(full_xi, "finishing", False)), 0.75, 1.15), 3)
    def_idx = round(clamp(_xi_score(active_xi, "defense", True) / max(0.35, _xi_score(full_xi, "defense", False)), 0.75, 1.15), 3)
    prg_idx = round(clamp(_xi_score(active_xi, "progression", True) / max(0.35, _xi_score(full_xi, "progression", False)), 0.75, 1.15), 3)
    avg_fit = round(sum(p.fitness for p in active_xi) / max(1, len(active_xi)), 3)
    # Bench quality is kept separate from starting-XI quality.
    bench_strength_idx = round(clamp(_xi_score(bench_profiles, "balanced", False) / full_ref, 0.75, 1.15), 3) if bench_profiles else 1.0
    bench_attack_idx = round(clamp(_xi_score(bench_profiles, "attack", False) / max(0.35, _xi_score(full_xi, "attack", False)), 0.75, 1.15), 3) if bench_profiles else 1.0
    bench_defense_idx = round(clamp(_xi_score(bench_profiles, "defense", False) / max(0.35, _xi_score(full_xi, "defense", False)), 0.75, 1.15), 3) if bench_profiles else 1.0

    # XI is observed; player ability is partly measured when ESPN statistics exist.
    # Confidence remains estimated because endpoint coverage and role-level data vary.
    measured_players = sum(1 for p in starter_profiles if _player_data(p.name))
    if len(starters) >= 10:
        conf = DataConfidence.ESTIMATED.value
    else:
        conf = DataConfidence.LOW_CONFIDENCE.value
    return LineupStrengthReport(
        strength_index=live_strength_index,
        delta_from_baseline=delta_l,
        attack_index=atk_idx,
        creation_index=cre_idx,
        finishing_index=fin_idx,
        defense_index=def_idx,
        progression_index=prg_idx,
        bench_strength_index=bench_strength_idx,
        bench_attack_index=bench_attack_idx,
        bench_defense_index=bench_defense_idx,
        starter_count=len(starters[:11]),
        bench_count=len(bench_profiles),
        rotation_count=int(rotated_count or 0),
        avg_fitness=avg_fit,
        key_starters_in_count=key_in_count,
        absolute_attack_index=absolute_attack_index,
        absolute_defense_index=absolute_defense_index,
        absolute_attack_confidence=absolute_attack_confidence,
        absolute_defense_confidence=absolute_defense_confidence,
        absolute_attack_players=absolute_attack_players,
        absolute_defense_players=absolute_defense_players,
        confidence=conf,
        note=(f"首发{len(starters)}人/替补{len(bench)}人，常规主力基准{len(full_xi)}人，"
              f"个人数据覆盖{measured_players}/{len(starter_profiles)}名首发，"
              f"绝对实力档案覆盖攻{absolute_attack_players}人/守{absolute_defense_players}人，"
              f"核心登场{key_in_count}次，未能匹配换人{unmatched_sub_count}次，均体能{avg_fit:.2f}"),
    )


def estimate_leading_team_control_quality(
    is_home_perspective: bool,
    hs: int,
    as_: int,
    stats: Dict[str, Any],
    proxy_xg_h: float,
    proxy_xg_a: float,
) -> ControlQualityReport:
    # Preserve missingness. A missing statistic is not an observed zero.
    raw_keys = ("shots_h", "shots_a", "sot_h", "sot_a", "corners_h", "corners_a",
                "saves_h", "saves_a", "poss_h", "poss_a")
    has_any_stat = any(stats.get(k) is not None for k in raw_keys)
    goal_diff = float(hs - as_) if is_home_perspective else float(as_ - hs)
    if is_home_perspective:
        my_sh, opp_sh = stats.get("shots_h"), stats.get("shots_a")
        my_sot, opp_sot = stats.get("sot_h"), stats.get("sot_a")
        my_cor, opp_cor = stats.get("corners_h"), stats.get("corners_a")
        my_sv, opp_sv = stats.get("saves_h"), stats.get("saves_a")
        my_pxg, opp_pxg = float(proxy_xg_h), float(proxy_xg_a)
    else:
        my_sh, opp_sh = stats.get("shots_a"), stats.get("shots_h")
        my_sot, opp_sot = stats.get("sot_a"), stats.get("sot_h")
        my_cor, opp_cor = stats.get("corners_a"), stats.get("corners_h")
        my_sv, opp_sv = stats.get("saves_a"), stats.get("saves_h")
        my_pxg, opp_pxg = float(proxy_xg_a), float(proxy_xg_h)

    if not has_any_stat:
        return ControlQualityReport(
            defense_pressure_d=0.0,
            counter_threat_c=0.15,
            opp_chance_quality_q=0.15,
            spd=round(clamp(goal_diff * 0.25, -1.0, 1.0), 3),
            is_fragile_lead=False,
            confidence=DataConfidence.MISSING.value,
        )

    def num(value: Any) -> Optional[float]:
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    my_sh, opp_sh, my_sot, opp_sot = map(num, (my_sh, opp_sh, my_sot, opp_sot))
    my_cor, opp_cor, my_sv, opp_sv = map(num, (my_cor, opp_cor, my_sv, opp_sv))

    # Chance quality only uses available evidence families, with weights
    # renormalized over the fields actually supplied by the provider.
    q_parts: List[Tuple[float, float]] = []
    if opp_sh is not None or opp_sot is not None:
        q_parts.append((0.38, clamp(opp_pxg / 1.8, 0.0, 1.0)))
    if opp_sot is not None:
        q_parts.append((0.34, clamp(opp_sot / 6.0, 0.0, 1.0)))
    if opp_sh is not None and opp_sot is not None and opp_sh > 0:
        q_parts.append((0.28, clamp(opp_sot / opp_sh, 0.0, 1.0)))
    q_quality = (
        sum(w * v for w, v in q_parts) / sum(w for w, _ in q_parts)
        if q_parts else 0.15
    )
    q_quality = clamp(q_quality, 0.0, 1.0)

    pressure_parts: List[Tuple[float, float]] = [(0.42, q_quality)]
    if my_cor is not None and opp_cor is not None:
        pressure_parts.append((0.25, clamp((opp_cor - my_cor) / 6.0, -0.5, 0.8)))
    if my_sv is not None and opp_sv is not None:
        pressure_parts.append((0.18, clamp((my_sv - opp_sv) / 4.0, -0.4, 0.8)))
    if my_sh is not None and opp_sh is not None:
        pressure_parts.append((0.25, -clamp((my_sh - opp_sh) / 10.0, -0.5, 0.8)))
    d_pressure = clamp(
        sum(w * v for w, v in pressure_parts) / sum(w for w, _ in pressure_parts),
        -1.0, 1.0,
    )

    counter_parts: List[Tuple[float, float]] = []
    if my_sh is not None or my_sot is not None:
        counter_parts.append((0.45, clamp(my_pxg / 1.5, 0.0, 1.0)))
    if my_sot is not None:
        counter_parts.append((0.35, clamp(my_sot / 5.0, 0.0, 1.0)))
    if my_sh is not None and my_sot is not None and my_sh > 0:
        counter_parts.append((0.20, clamp(my_sot / my_sh, 0.0, 1.0)))
    c_counter = (
        sum(w * v for w, v in counter_parts) / sum(w for w, _ in counter_parts)
        if counter_parts else 0.15
    )
    c_counter = clamp(c_counter, 0.0, 1.0)

    # Score-performance divergence is computed only from available process data.
    norm_score_adv = clamp(goal_diff / 2.0, -1.5, 1.5)
    process_parts: List[Tuple[float, float]] = []
    if (my_sh is not None or my_sot is not None) and (opp_sh is not None or opp_sot is not None):
        process_parts.append((0.65, clamp((my_pxg - opp_pxg) / 1.2, -1.5, 1.5)))
    if my_sh is not None and opp_sh is not None:
        process_parts.append((0.35, clamp((my_sh - opp_sh) / 10.0, -1.0, 1.0)))
    norm_opp_adv = (
        sum(w * v for w, v in process_parts) / sum(w for w, _ in process_parts)
        if process_parts else 0.0
    )
    spd = round(clamp(norm_score_adv - norm_opp_adv, -2.0, 2.0), 3)
    is_fragile_lead = bool(goal_diff >= 1 and spd > 0.55 and q_quality > 0.35)

    complete_core = all(stats.get(k) is not None for k in ("shots_h", "shots_a", "sot_h", "sot_a"))
    confidence = DataConfidence.OBSERVED.value if complete_core else DataConfidence.LOW_CONFIDENCE.value
    return ControlQualityReport(
        defense_pressure_d=round(d_pressure, 3),
        counter_threat_c=round(c_counter, 3),
        opp_chance_quality_q=round(q_quality, 3),
        spd=spd,
        is_fragile_lead=is_fragile_lead,
        confidence=confidence,
    )

def classify_match_state(
    is_home_perspective: bool,
    minute: int,
    hs: int,
    as_: int,
    stats: Dict[str, Any],
    lineup_report: LineupStrengthReport,
    control_report: ControlQualityReport,
    base_lam_self: float,
    base_lam_opp: float,
) -> MatchStateVector:
    if is_home_perspective:
        diff = hs - as_
        red_self, red_opp = int(stats.get("red_h") or 0), int(stats.get("red_a") or 0)
        poss_self, poss_opp = stats.get("poss_h"), stats.get("poss_a")
        shots_self, shots_opp = stats.get("shots_h"), stats.get("shots_a")
    else:
        diff = as_ - hs
        red_self, red_opp = int(stats.get("red_a") or 0), int(stats.get("red_h") or 0)
        poss_self, poss_opp = stats.get("poss_a"), stats.get("poss_h")
        shots_self, shots_opp = stats.get("shots_a"), stats.get("shots_h")

    if diff >= 2:
        score_state = "LEADING_2PLUS"
    elif diff == 1:
        score_state = "LEADING_1"
    elif diff == -1:
        score_state = "TRAILING_1"
    elif diff <= -2:
        score_state = "TRAILING_2PLUS"
    else:
        score_state = "EVEN"

    if red_self > 0 and red_opp > 0:
        red_card_state = "BOTH_DOWN"
    elif red_self > 0:
        red_card_state = "SELF_DOWN"
    elif red_opp > 0:
        red_card_state = "OPP_DOWN"
    else:
        red_card_state = "NONE"

    # Renormalize dominance weights when provider fields are missing.
    dom_parts: List[Tuple[float, float]] = [
        (0.20, clamp((float(base_lam_self) - float(base_lam_opp)) / 1.2, -0.5, 0.5))
    ]
    if poss_self is not None and poss_opp is not None:
        dom_parts.append((0.45, clamp((float(poss_self) - float(poss_opp)) / 100.0, -1.0, 1.0)))
    if shots_self is not None and shots_opp is not None:
        dom_parts.append((0.35, clamp((float(shots_self) - float(shots_opp)) / 10.0, -0.8, 0.8)))
    dom_score = sum(w * v for w, v in dom_parts) / sum(w for w, _ in dom_parts)
    if dom_score > 0.14:
        dominance = "DOMINANT_SELF"
    elif dom_score < -0.14:
        dominance = "DOMINANT_OPP"
    else:
        dominance = "BALANCED"

    if lineup_report.delta_from_baseline >= 0.03 or lineup_report.key_starters_in_count >= 2:
        lineup_strength = "RECOVERING"
    elif lineup_report.strength_index < 0.88 or lineup_report.delta_from_baseline <= -0.04:
        lineup_strength = "DEPLETED"
    else:
        lineup_strength = "STEADY"

    if shots_self is not None and shots_opp is not None:
        tot_shots = float(shots_self) + float(shots_opp)
        pace_factor = tot_shots / max(15.0, float(minute) * 0.28)
        if pace_factor > 1.22:
            tempo = "HIGH"
        elif pace_factor < 0.72:
            tempo = "SLOWED"
        else:
            tempo = "NORMAL"
    else:
        tempo = "NORMAL"

    if diff >= 1 and control_report.defense_pressure_d > 0.25:
        defensive_block = "LOW_BLOCK"
    elif dominance == "DOMINANT_SELF" or diff <= -1:
        defensive_block = "HIGH_PRESS"
    else:
        defensive_block = "MID_BLOCK"

    fit = lineup_report.avg_fitness
    if minute >= 78 or fit < 0.84:
        fatigue = "CRITICAL"
    elif minute >= 62 or fit < 0.90:
        fatigue = "TIRED"
    elif minute >= 40 or fit < 0.96:
        fatigue = "MODERATE"
    else:
        fatigue = "FRESH"

    tags: List[str] = []
    if dominance == "DOMINANT_SELF" and shots_self is not None and shots_opp is not None and float(shots_self) >= float(shots_opp) + 4:
        tags.append("强队压制")
    if diff >= 1 and control_report.spd > 0.55:
        tags.append("偷袭领先")
    if diff <= -1 and dominance == "DOMINANT_SELF":
        tags.append("落后强攻")
    if lineup_strength == "RECOVERING":
        tags.append("阵容恢复")
    if diff >= 2 and dominance == "DOMINANT_SELF" and minute >= 55:
        tags.append("领先控场降速")
    if diff >= 1 and defensive_block == "LOW_BLOCK":
        tags.append("低位防守承压")
    if diff >= 1 and control_report.counter_threat_c >= 0.45:
        tags.append("反击威胁活跃")
    if diff <= -1 and minute >= 75:
        tags.append("末段全线压上")
    if fatigue in ("TIRED", "CRITICAL"):
        tags.append("体能消耗明显")
    if red_card_state == "SELF_DOWN":
        tags.append("少打一人")
    elif red_card_state == "OPP_DOWN":
        tags.append("多打一人")
    if not tags:
        tags.append("均势对抗")

    return MatchStateVector(
        score_state=score_state,
        dominance=dominance,
        lineup_strength=lineup_strength,
        tempo=tempo,
        defensive_block=defensive_block,
        fatigue=fatigue,
        red_card_state=red_card_state,
        tags=tags,
        d_pressure=control_report.defense_pressure_d,
        c_counter=control_report.counter_threat_c,
        q_quality=control_report.opp_chance_quality_q,
        spd=control_report.spd,
    )

def _lineup_confidence_scale(report: Optional[LineupStrengthReport]) -> float:
    if report is None:
        return 0.0
    return {
        DataConfidence.OBSERVED.value: 0.55,
        # XI names/positions and substitution events are provider-observed, while
        # individual ability remains estimated. Give this evidence useful but
        # still conservative influence on the remaining-goal hazard.
        DataConfidence.ESTIMATED.value: 0.50,
        DataConfidence.LOW_CONFIDENCE.value: 0.22,
        DataConfidence.MISSING.value: 0.0,
    }.get(str(report.confidence), 0.0)


def _lineup_log_rate_adjustment(
    lineup_self: Optional[LineupStrengthReport],
    lineup_opp: Optional[LineupStrengthReport],
) -> float:
    """Existing live-XI relative-strength adjustment; kept unchanged for in-play."""
    if lineup_self is None and lineup_opp is None:
        return 0.0
    own = lineup_self or LineupStrengthReport(confidence=DataConfidence.MISSING.value)
    opp = lineup_opp or LineupStrengthReport(confidence=DataConfidence.MISSING.value)
    own_weights = (
        (0.36, own.attack_index),
        (0.26, own.creation_index),
        (0.18, own.finishing_index),
        (0.12, own.progression_index),
    )
    own_log = sum(weight * math.log(clamp(index, 0.75, 1.15)) for weight, index in own_weights)
    # Opponent defensive-XI quality changes the same side's scoring hazard.
    opp_def_log = -0.38 * math.log(clamp(opp.defense_index, 0.75, 1.15))
    adjustment = _lineup_confidence_scale(own) * own_log + _lineup_confidence_scale(opp) * opp_def_log
    return clamp(adjustment, -0.18, 0.18)


def _lineup_absolute_quality_log_rate_adjustment(
    lineup_self: Optional[LineupStrengthReport],
    lineup_opp: Optional[LineupStrengthReport],
) -> float:
    """Scheduled-only player-level XI quality matchup correction.

    Relative rotation strength is already present in the base lambda. This
    separate function consumes only observed cross-team player profiles and
    is deliberately not called by the in-play hazard path.
    """
    if lineup_self is None and lineup_opp is None:
        return 0.0
    own = lineup_self or LineupStrengthReport(confidence=DataConfidence.MISSING.value)
    opp = lineup_opp or LineupStrengthReport(confidence=DataConfidence.MISSING.value)
    own_attack = clamp(float(own.absolute_attack_index or 1.0), 0.85, 1.15)
    opp_defense = clamp(float(opp.absolute_defense_index or 1.0), 0.85, 1.15)
    # Small, symmetric, neutral-centred correction. Indices are already
    # shrunk toward one according to player coverage and profile reliability.
    adjustment = 0.24 * (math.log(own_attack) - math.log(opp_defense))
    return clamp(adjustment, -0.08, 0.08)


def _state_for_score_difference(
    base_state: MatchStateVector,
    score_diff_self: int,
    minute: float,
) -> MatchStateVector:
    """Refresh score-dependent tags for a hypothetical future score state."""
    if score_diff_self >= 2:
        score_state = "LEADING_2PLUS"
    elif score_diff_self == 1:
        score_state = "LEADING_1"
    elif score_diff_self <= -2:
        score_state = "TRAILING_2PLUS"
    elif score_diff_self == -1:
        score_state = "TRAILING_1"
    else:
        score_state = "EVEN"

    score_tags = {"领先控场降速", "末段全线压上", "偷袭领先", "落后强攻", "低位防守承压"}
    tags = [tag for tag in base_state.tags if tag not in score_tags]

    # Rebuild score-dependent tactical behavior for this hypothetical score.
    # Keep observed dominance/pressure/spd untouched: only the score response changes.
    if score_diff_self >= 1 and base_state.d_pressure > 0.25:
        defensive_block = "LOW_BLOCK"
    elif base_state.dominance == "DOMINANT_SELF" or score_diff_self <= -1:
        defensive_block = "HIGH_PRESS"
    else:
        defensive_block = "MID_BLOCK"

    if score_diff_self >= 1 and base_state.spd > 0.55:
        tags.append("偷袭领先")
    if score_diff_self <= -1 and base_state.dominance == "DOMINANT_SELF":
        tags.append("落后强攻")
    if score_diff_self >= 2 and base_state.dominance == "DOMINANT_SELF" and minute >= 55.0:
        tags.append("领先控场降速")
    if score_diff_self <= -1 and minute >= 75.0:
        tags.append("末段全线压上")
    if score_diff_self >= 1 and defensive_block == "LOW_BLOCK":
        tags.append("低位防守承压")

    return replace(
        base_state,
        score_state=score_state,
        defensive_block=defensive_block,
        tags=tags,
    )


def update_bayesian_creation_state(
    prev_meta: Dict[str, Any],
    minute: int,
    d_proxy_xg_h: float,
    d_proxy_xg_a: float,
    d_finishing_sot_h: float = 0.0,
    d_finishing_sot_a: float = 0.0,
    d_non_pen_goals_h: int = 0,
    d_non_pen_goals_a: int = 0,
    d_penalty_goals_h: int = 0,
    d_penalty_goals_a: int = 0,
    creation_reliability_h: float = 0.0,
    creation_reliability_a: float = 0.0,
    d_proxy_xg_correction_h: float = 0.0,
    d_proxy_xg_correction_a: float = 0.0,
) -> Dict[str, Any]:
    """
    Maintain separate posteriors for chance creation and finishing conversion.

    Missing shot data is not treated as zero chance creation. Goals are excluded
    from the creation proxy and enter only the separate finishing posterior.
    """
    prior_alpha = 2.0
    prior_beta = 2.0  # 1.0 proxy-xG per 90 minutes
    finishing_prior_alpha = 3.0
    finishing_prior_beta = 7.0  # 30% prior conversion among shots on target
    finishing_reliability = 0.35
    legacy_minute = float(prev_meta.get("bayes_creation_minute", 0.0) or 0.0)

    result: Dict[str, Any] = {}
    for side, delta_xg, delta_sot, delta_goals, delta_penalty_goals, reliability, correction_xg in (
        ("h", d_proxy_xg_h, d_finishing_sot_h, d_non_pen_goals_h, d_penalty_goals_h, creation_reliability_h, d_proxy_xg_correction_h),
        ("a", d_proxy_xg_a, d_finishing_sot_a, d_non_pen_goals_a, d_penalty_goals_a, creation_reliability_a, d_proxy_xg_correction_a),
    ):
        old_creation = prev_meta.get(f"bayes_creation_state_{side}") or {}
        alpha = max(0.01, float(old_creation.get("alpha", prior_alpha)))
        beta = max(0.01, float(old_creation.get("beta", prior_beta)))
        last_minute = float(old_creation.get("last_minute", legacy_minute))
        elapsed_min = max(0.0, float(minute) - last_minute)
        reliability = clamp(float(reliability or 0.0), 0.0, 1.0)

        # Only accrue exposure while this side's shot feed is actually present.
        # Missing feed time advances the clock but is not interpreted as zero chances.
        if reliability > 0.0:
            alpha += reliability * max(0.0, float(delta_xg or 0.0))
            beta += reliability * (elapsed_min / 90.0)
        # A late-arriving goal can reclassify a previously counted SOT.
        # Its stored weighted evidence is removed exactly once; never below prior.
        alpha = max(prior_alpha, alpha - max(0.0, float(correction_xg or 0.0)))
        posterior_rate = alpha / beta
        creation_ratio = posterior_rate / (prior_alpha / prior_beta)
        creation_multiplier = clamp(creation_ratio, 0.80, 1.25)

        old_finishing = prev_meta.get(f"bayes_finishing_state_{side}") or {}
        goals = max(0.0, float(delta_goals or 0.0))
        sot = max(0.0, float(delta_sot or 0.0))

        # Reconstruct the cumulative evidence from the prior state. This also
        # supports snapshots written by the first v2 revision, which stored
        # alpha/beta but not the raw cumulative counters.
        if "total_non_penalty_goals" in old_finishing:
            total_goals = max(0.0, float(old_finishing.get("total_non_penalty_goals", 0.0))) + goals
            total_sot = max(0.0, float(old_finishing.get("total_sot_attempts", 0.0))) + sot
            total_penalty_goals = max(0.0, float(old_finishing.get("total_penalty_goals", 0.0))) + max(0.0, float(delta_penalty_goals or 0.0))
        else:
            legacy_alpha = float(old_finishing.get("alpha", finishing_prior_alpha))
            legacy_beta = float(old_finishing.get("beta", finishing_prior_beta))
            legacy_successes = max(0.0, (legacy_alpha - finishing_prior_alpha) / finishing_reliability)
            legacy_failures = max(0.0, (legacy_beta - finishing_prior_beta) / finishing_reliability)
            total_goals = legacy_successes + goals
            total_sot = legacy_successes + legacy_failures + sot
            total_penalty_goals = max(0.0, float(delta_penalty_goals or 0.0))

        # Goal events and box-score counters can arrive in different refreshes.
        # Derive successes/failures from cumulative totals so a delayed goal
        # reclassifies a previously observed SOT instead of being counted twice.
        eligible_sot = max(0.0, total_sot - total_penalty_goals)
        effective_sot = max(eligible_sot, total_goals)
        non_goal_sot = max(0.0, effective_sot - total_goals)
        finish_alpha = finishing_prior_alpha + finishing_reliability * total_goals
        finish_beta = finishing_prior_beta + finishing_reliability * non_goal_sot
        conversion_rate = finish_alpha / (finish_alpha + finish_beta)
        prior_conversion_rate = finishing_prior_alpha / (finishing_prior_alpha + finishing_prior_beta)
        finishing_ratio = conversion_rate / prior_conversion_rate
        finishing_multiplier = clamp(finishing_ratio ** 0.35, 0.94, 1.06)

        # Chance creation remains dominant; finishing is a smaller independent correction.
        attack_multiplier = math.exp(
            0.75 * math.log(creation_multiplier)
            + 0.25 * math.log(finishing_multiplier)
        )

        evidence_added = reliability > 0.0 and (
            float(delta_xg or 0.0) > 0.0 or float(correction_xg or 0.0) > 0.0
        )
        exposure_added = reliability > 0.0 and elapsed_min > 0.0
        posterior_changed = abs(alpha - float(old_creation.get("alpha", prior_alpha))) > 1e-9 or abs(
            beta - float(old_creation.get("beta", prior_beta))
        ) > 1e-9
        update_status = (
            "EVIDENCE_AND_EXPOSURE_UPDATED" if evidence_added and exposure_added
            else "EVIDENCE_UPDATED" if evidence_added
            else "EXPOSURE_UPDATED" if exposure_added
            else "NO_NEW_EVIDENCE"
        )
        result[f"bayes_creation_state_{side}"] = {
            "alpha": round(alpha, 6),
            "beta": round(beta, 6),
            "posterior_rate_per_90": round(posterior_rate, 4),
            "prior_rate_per_90": 1.0,
            "evidence_reliability": reliability,
            "last_minute": max(last_minute, float(minute)),
            "exposure_min_added": round(elapsed_min if reliability > 0.0 else 0.0, 2),
            "update_status": update_status,
            "posterior_changed": posterior_changed,
            "evidence_added": evidence_added,
        }
        result[f"bayes_creation_multiplier_{side}"] = round(creation_multiplier, 4)
        result[f"bayes_finishing_state_{side}"] = {
            "alpha": round(finish_alpha, 6),
            "beta": round(finish_beta, 6),
            "conversion_rate": round(conversion_rate, 4),
            "prior_conversion_rate": prior_conversion_rate,
            "evidence_reliability": finishing_reliability,
            "total_non_penalty_goals": round(total_goals, 3),
            "total_sot_attempts": round(total_sot, 3),
            "total_penalty_goals": round(total_penalty_goals, 3),
            "effective_sot_attempts": round(effective_sot, 3),
        }
        result[f"bayes_finishing_multiplier_{side}"] = round(finishing_multiplier, 4)
        result[f"bayes_attack_multiplier_{side}"] = round(attack_multiplier, 4)

    result["bayes_creation_minute"] = max(legacy_minute, float(minute))
    result["bayes_creation_model"] = "gamma_poisson_proxy_xg_plus_beta_binomial_finishing_v2"
    result["bayes_creation_delta_xg_h"] = round(max(0.0, float(d_proxy_xg_h or 0.0)), 4)
    result["bayes_creation_delta_xg_a"] = round(max(0.0, float(d_proxy_xg_a or 0.0)), 4)
    result["bayes_creation_elapsed_min"] = round(max(0.0, float(minute) - legacy_minute), 2)
    return result

def compute_late_pressure_warning(
    minute: int,
    hs: int,
    as_: int,
    stats: Dict[str, Any],
    prev_meta: Dict[str, Any],
    prev_minute: Optional[int],
) -> Dict[str, Any]:
    """Conservative late-game pressure signal from fresh cumulative-stat deltas.

    It is deliberately separate from Bayesian evidence: it uses the latest
    observed interval only, requires both shot and corner feeds, and never
    treats missing or regressed counters as zero.
    """
    result = {
        "pressure_warning_h": 0.0,
        "pressure_warning_a": 0.0,
        "pressure_warning_status": "inactive",
        "pressure_warning_interval_min": None,
        "pressure_warning_reason": "before_pressure_window",
    }
    # Fresh pressure matters while a team is defending any lead, not only
    # after 80 minutes at a level score. LFMS applies contextual weighting.
    if int(minute) < 55:
        return result
    if prev_minute is None:
        result.update({"pressure_warning_status": "unavailable", "pressure_warning_reason": "no_previous_snapshot"})
        return result
    elapsed = float(minute) - float(prev_minute)
    if elapsed < 1.0 or elapsed > 20.0:
        result.update({"pressure_warning_status": "stale", "pressure_warning_reason": "snapshot_interval_out_of_range"})
        return result

    def delta(key: str) -> Optional[float]:
        cur = stats.get(key)
        old = prev_meta.get(key)
        if cur is None or old is None:
            return None
        try:
            cur_f, old_f = float(cur), float(old)
        except (TypeError, ValueError):
            return None
        if cur_f < old_f:
            return None
        return cur_f - old_f

    signals: Dict[str, float] = {}
    for side in ("h", "a"):
        d_sh = delta(f"shots_{side}")
        d_sot = delta(f"sot_{side}")
        d_cor = delta(f"corners_{side}")
        if d_sh is None or d_sot is None or d_cor is None:
            continue
        if d_sot > d_sh + 1e-6:
            continue
        # Shots and shots-on-target are one correlated evidence family.
        shot_signal = max(
            clamp(d_sh / max(1.0, elapsed * 0.40), 0.0, 1.0),
            clamp(d_sot / max(1.0, elapsed * 0.20), 0.0, 1.0),
        )
        corner_signal = clamp(d_cor / max(1.0, elapsed * 0.20), 0.0, 1.0)
        # Require both independent families; no single corner burst can trigger it.
        score = (
            clamp(0.65 * shot_signal + 0.35 * corner_signal, 0.0, 1.0)
            if shot_signal > 0.0 and corner_signal > 0.0 else 0.0
        )
        signals[side] = round(score, 4)

    if len(signals) != 2:
        result.update({"pressure_warning_status": "low_confidence", "pressure_warning_reason": "incomplete_or_regressed_stats"})
        return result

    result.update({
        "pressure_warning_h": signals["h"],
        "pressure_warning_a": signals["a"],
        "pressure_warning_status": "observed",
        "pressure_warning_interval_min": round(elapsed, 2),
        "pressure_warning_reason": "fresh_level_score_interval",
    })
    return result


def _hazard_rate_at_minute(
    base_lam_self: float,
    base_lam_opp: float,
    u_min: float,
    cur_min: float,
    state_self: MatchStateVector,
    state_opp: MatchStateVector,
    pxg_self: float,
    pxg_opp: float,
    bayes_attack_mod_self: float = 1.0,
    lineup_self: Optional[LineupStrengthReport] = None,
    lineup_opp: Optional[LineupStrengthReport] = None,
    substitution_mod_self: float = 1.0,
    pressure_warning_self: float = 0.0,
    possession_self: Optional[float] = None,
    possession_opp: Optional[float] = None,
    shots_self: Optional[float] = None,
    shots_opp: Optional[float] = None,
    momentum_multiplier_self: float = 1.0,
    lead_fragility_multiplier_self: float = 1.0,
) -> float:
    base_rate = max(0.0005, float(base_lam_self) / 90.0)
    log_base = math.log(base_rate)

    l_feat = clamp(
        (1.0 if "阵容恢复" in state_self.tags else 0.0) * 0.14
        - (1.0 if state_self.red_card_state == "SELF_DOWN" else 0.0) * 0.34
        + (1.0 if state_self.red_card_state == "OPP_DOWN" else 0.0) * 0.18,
        -0.55,
        0.35,
    )

    # Combined Bayesian attack posterior replaces the old cumulative proxy-xG heuristic;
    # chance creation and finishing are separate inputs, so the same shot is not counted twice.
    attack_log_ratio = math.log(clamp(float(bayes_attack_mod_self), 0.80, 1.25))
    fragile_opp_bonus = 0.14 if (state_opp.score_state in ("LEADING_1", "LEADING_2PLUS") and state_opp.spd > 0.55) else 0.0
    p_feat = clamp(0.65 * attack_log_ratio + fragile_opp_bonus, -0.25, 0.32)

    s_feat = 0.0
    if state_self.score_state in ("TRAILING_1", "TRAILING_2PLUS"):
        # A larger deficit should not receive a smaller attacking response.
        # Urgency rises gradually as the match approaches its end, while the
        # capped log-rate adjustment avoids treating desperation as guaranteed
        # attacking quality or a guaranteed goal.
        deficit = 1 if state_self.score_state == "TRAILING_1" else 2
        deficit_pressure = 0.12 if deficit == 1 else 0.18
        time_pressure = 0.06 * clamp((u_min - 45.0) / 40.0, 0.0, 1.0)
        s_feat += min(0.26, deficit_pressure + time_pressure)
    elif state_self.score_state == "LEADING_2PLUS" and "领先控场降速" in state_self.tags:
        s_feat -= 0.18
    elif state_self.score_state == "LEADING_1" and state_self.d_pressure > 0.30:
        s_feat -= 0.08

    t_feat = 0.0
    if state_opp.defensive_block == "LOW_BLOCK":
        t_feat -= 0.09
    if "末段全线压上" in state_opp.tags and u_min >= 75.0:
        t_feat += 0.14

    late_u = clamp((u_min - 60.0) / 30.0, 0.0, 1.0)
    fatigue_u = 0.0
    if u_min >= 65.0:
        fatigue_u += 0.09 * late_u
        if "体能消耗明显" in state_opp.tags:
            fatigue_u += 0.08 * late_u
        if state_self.score_state in ("TRAILING_1", "TRAILING_2PLUS") and u_min >= 75.0:
            fatigue_u += 0.10 * clamp((u_min - 75.0) / 15.0, 0.0, 1.0)

    lineup_log = _lineup_log_rate_adjustment(lineup_self, lineup_opp)
    # Substitutions are already represented by the reconstructed live XI above.
    # Applying a second scalar (especially an AI guess) would double-count the
    # same event and could reward every ordinary substitution with a fixed boost.
    sub_log = 0.0
    # Interval pressure is consumed once by LFMS; do not double-count it here.
    pressure_log = 0.0

    # Possession is a weak contextual signal, not a direct goal-probability conversion.
    # Damp it when shot volume contradicts possession (sterile circulation).
    possession_log = 0.0
    if possession_self is not None and possession_opp is not None:
        try:
            poss_s, poss_o = float(possession_self), float(possession_opp)
            if 0.0 <= poss_s <= 100.0 and 0.0 <= poss_o <= 100.0 and 85.0 <= poss_s + poss_o <= 115.0:
                poss_signal = clamp((poss_s - 50.0) / 25.0, -1.0, 1.0)
                activity_weight = 1.0
                if shots_self is not None and shots_opp is not None:
                    sh_s, sh_o = max(0.0, float(shots_self)), max(0.0, float(shots_opp))
                    if (poss_signal > 0.0 and sh_s < sh_o) or (poss_signal < 0.0 and sh_s > sh_o):
                        activity_weight = 0.35
                    elif sh_s + sh_o <= 0.0:
                        activity_weight = 0.50
                possession_log = 0.025 * poss_signal * activity_weight
        except (TypeError, ValueError):
            possession_log = 0.0

    beta_l, beta_p, beta_s, beta_t, beta_f = 0.85, 0.80, 0.85, 0.80, 0.85
    log_h_u = (
        log_base + beta_l * l_feat + beta_p * p_feat + beta_s * s_feat
        + beta_t * t_feat + beta_f * fatigue_u + lineup_log + sub_log + pressure_log
        + possession_log + math.log(clamp(float(momentum_multiplier_self), 0.85, 1.20))
        + math.log(clamp(float(lead_fragility_multiplier_self), 0.88, 1.24))
    )
    return math.exp(clamp(log_h_u, -8.0, -0.5))


def compute_dynamic_hazard_lambdas(
    base_lam_h: float,
    base_lam_a: float,
    minute: int,
    hs: int,
    as_: int,
    stats: Dict[str, Any],
    events: Optional[List[Dict[str, Any]]],
    lineup_h: LineupStrengthReport,
    lineup_a: LineupStrengthReport,
    state_h: MatchStateVector,
    state_a: MatchStateVector,
    proxy_xg_h: float = 0.0,
    proxy_xg_a: float = 0.0,
    substitution_mod_h: float = 1.0,
    substitution_mod_a: float = 1.0,
    bayes_attack_mod_h: float = 1.0,
    bayes_attack_mod_a: float = 1.0,
    pressure_warning_h: float = 0.0,
    pressure_warning_a: float = 0.0,
) -> Tuple[float, float, Dict[str, Any]]:
    # parse_clock_info 已把 90+N 转成绝对分钟；不再把所有补时统一钳制到 90。
    cur_m = float(clamp(minute, 0, 110))
    if cur_m < 90.0:
        end_m = 91.5  # 常规时间后保留 1.5 分钟的平均补时期望
    else:
        end_m = min(111.5, cur_m + 1.5)  # 已进入补时后，按当前时钟继续估计剩余 1.5 分钟

    if cur_m >= end_m:
        return 0.0, 0.0, {
            "hazard_integral_h": 0.0,
            "hazard_integral_a": 0.0,
            "state_tags_h": state_h.tags,
            "state_tags_a": state_a.tags,
            "score_transition_model": "minute_step_competing_hazards",
            "score_transition_steps": 0,
        }

    # 保留完整的双方进球增量状态，而不只保留净胜球差。
    # 危险率仍只依赖净胜球差，因此状态转移计算保持一致；完整状态用于直接生成最终比分矩阵。
    step_size = 0.5
    scoreline_dist: Dict[Tuple[int, int], float] = {(0, 0): 1.0}
    expected_h = 0.0
    expected_a = 0.0
    steps = 0
    t = cur_m

    while t < end_m - 1e-9:
        dt = min(step_size, end_m - t)
        mid_u = t + 0.5 * dt
        next_dist: Dict[Tuple[int, int], float] = {}

        for (goals_h, goals_a), state_prob in scoreline_dist.items():
            if state_prob <= 1e-12:
                continue
            score_diff = (int(hs) + goals_h) - (int(as_) + goals_a)
            dyn_state_h = _state_for_score_difference(state_h, score_diff, mid_u)
            dyn_state_a = _state_for_score_difference(state_a, -score_diff, mid_u)

            cmm = comeback_features(mid_u, events or [], stats, dyn_state_h, dyn_state_a)
            lfms_h = lead_fragility_features(
                mid_u, dyn_state_h, dyn_state_a, cmm, pressure_warning_h, pressure_warning_a
            )
            cmm_a = {
                **cmm,
                "defensive_vulnerability_h": cmm.get("defensive_vulnerability_a", 0.0),
                "defensive_vulnerability_a": cmm.get("defensive_vulnerability_h", 0.0),
            }
            lfms_a = lead_fragility_features(
                mid_u, dyn_state_a, dyn_state_h, cmm_a, pressure_warning_a, pressure_warning_h
            )
            rate_h = _hazard_rate_at_minute(
                base_lam_self=base_lam_h,
                base_lam_opp=base_lam_a,
                u_min=mid_u,
                cur_min=cur_m,
                state_self=dyn_state_h,
                state_opp=dyn_state_a,
                pxg_self=proxy_xg_h,
                pxg_opp=proxy_xg_a,
                bayes_attack_mod_self=bayes_attack_mod_h,
                lineup_self=lineup_h,
                lineup_opp=lineup_a,
                substitution_mod_self=substitution_mod_h,
                pressure_warning_self=pressure_warning_h,
                possession_self=stats.get("poss_h"), possession_opp=stats.get("poss_a"),
                shots_self=stats.get("shots_h"), shots_opp=stats.get("shots_a"),
                momentum_multiplier_self=cmm["momentum_multiplier_h"],
                lead_fragility_multiplier_self=lfms_h["hazard_multiplier"],
            )
            rate_a = _hazard_rate_at_minute(
                base_lam_self=base_lam_a,
                base_lam_opp=base_lam_h,
                u_min=mid_u,
                cur_min=cur_m,
                state_self=dyn_state_a,
                state_opp=dyn_state_h,
                pxg_self=proxy_xg_a,
                pxg_opp=proxy_xg_h,
                bayes_attack_mod_self=bayes_attack_mod_a,
                lineup_self=lineup_a,
                lineup_opp=lineup_h,
                substitution_mod_self=substitution_mod_a,
                pressure_warning_self=pressure_warning_a,
                possession_self=stats.get("poss_a"), possession_opp=stats.get("poss_h"),
                shots_self=stats.get("shots_a"), shots_opp=stats.get("shots_h"),
                momentum_multiplier_self=cmm["momentum_multiplier_a"],
                lead_fragility_multiplier_self=lfms_a["hazard_multiplier"],
            )

            total_rate = max(0.0, rate_h + rate_a)
            if total_rate <= 0.0:
                p_h_goal = p_a_goal = 0.0
                p_no_goal = 1.0
            else:
                p_any_goal = -math.expm1(-total_rate * dt)
                p_h_goal = p_any_goal * rate_h / total_rate
                p_a_goal = p_any_goal * rate_a / total_rate
                p_no_goal = max(0.0, 1.0 - p_h_goal - p_a_goal)

            mass = state_prob
            next_dist[(goals_h, goals_a)] = next_dist.get((goals_h, goals_a), 0.0) + mass * p_no_goal
            next_dist[(goals_h + 1, goals_a)] = next_dist.get((goals_h + 1, goals_a), 0.0) + mass * p_h_goal
            next_dist[(goals_h, goals_a + 1)] = next_dist.get((goals_h, goals_a + 1), 0.0) + mass * p_a_goal
            expected_h += mass * p_h_goal
            expected_a += mass * p_a_goal

        # 浮点误差下重新归一，保持每一步概率质量为 1。
        total_mass = sum(next_dist.values())
        if total_mass > 0.0:
            scoreline_dist = {k: v / total_mass for k, v in next_dist.items()}
        else:
            scoreline_dist = {(0, 0): 1.0}
        t += dt
        steps += 1

    # Derive the displayed remaining-goal expectations from the final joint
    # distribution itself. This keeps the λ diagnostics mathematically aligned
    # with the exact score matrix and avoids the old arbitrary 3.80 display cap.
    distribution_mass = sum(scoreline_dist.values())
    if distribution_mass <= 0.0 or not math.isfinite(distribution_mass):
        scoreline_dist = {(0, 0): 1.0}
        distribution_mass = 1.0
    else:
        scoreline_dist = {
            key: prob / distribution_mass
            for key, prob in scoreline_dist.items()
            if prob > 0.0 and math.isfinite(prob)
        }
        distribution_mass = sum(scoreline_dist.values()) or 1.0
        scoreline_dist = {key: prob / distribution_mass for key, prob in scoreline_dist.items()}

    distribution_expected_h = sum(gh * prob for (gh, _), prob in scoreline_dist.items())
    distribution_expected_a = sum(ga * prob for (_, ga), prob in scoreline_dist.items())
    lam_h_rem = round(max(0.0, distribution_expected_h), 4)
    lam_a_rem = round(max(0.0, distribution_expected_a), 4)
    p_home_lead = sum(p for (gh, ga), p in scoreline_dist.items() if int(hs) + gh > int(as_) + ga)
    p_level = sum(p for (gh, ga), p in scoreline_dist.items() if int(hs) + gh == int(as_) + ga)
    p_away_lead = sum(p for (gh, ga), p in scoreline_dist.items() if int(hs) + gh < int(as_) + ga)
    scoreline_probs = {
        f"{int(hs) + gh}-{int(as_) + ga}": round(prob, 12)
        for (gh, ga), prob in scoreline_dist.items()
        if prob > 1e-12
    }

    meta_extra = {
        "hazard_integral_h": lam_h_rem,
        "hazard_integral_a": lam_a_rem,
        "lineup_strength_h": lineup_h.strength_index,
        "lineup_strength_a": lineup_a.strength_index,
        "lineup_delta_h": lineup_h.delta_from_baseline,
        "lineup_delta_a": lineup_a.delta_from_baseline,
        "lineup_attack_index_h": lineup_h.attack_index,
        "lineup_attack_index_a": lineup_a.attack_index,
        "lineup_creation_index_h": lineup_h.creation_index,
        "lineup_creation_index_a": lineup_a.creation_index,
        "lineup_finishing_index_h": lineup_h.finishing_index,
        "lineup_finishing_index_a": lineup_a.finishing_index,
        "lineup_defense_index_h": lineup_h.defense_index,
        "lineup_defense_index_a": lineup_a.defense_index,
        "lineup_progression_index_h": lineup_h.progression_index,
        "lineup_progression_index_a": lineup_a.progression_index,
        "lineup_conf_h": lineup_h.confidence,
        "lineup_conf_a": lineup_a.confidence,
        "substitution_mod_h": round(float(substitution_mod_h), 3),
        "substitution_mod_a": round(float(substitution_mod_a), 3),
        "bayes_attack_multiplier_h": round(float(bayes_attack_mod_h), 4),
        "bayes_attack_multiplier_a": round(float(bayes_attack_mod_a), 4),
        "state_vector_h": asdict(state_h),
        "state_vector_a": asdict(state_a),
        "state_tags_h": state_h.tags,
        "state_tags_a": state_a.tags,
        "spd_h": state_h.spd,
        "spd_a": state_a.spd,
        "score_transition_model": "minute_step_competing_hazards_joint_scoreline_v3_lfms",
        "lead_fragility_momentum_shift": {
            "home": lead_fragility_features(
                cur_m, state_h, state_a,
                comeback_features(cur_m, events or [], stats, state_h, state_a),
                pressure_warning_h, pressure_warning_a,
            ),
            "away": lead_fragility_features(
                cur_m, state_a, state_h,
                {
                    **comeback_features(cur_m, events or [], stats, state_h, state_a),
                    "defensive_vulnerability_h": comeback_features(cur_m, events or [], stats, state_h, state_a).get("defensive_vulnerability_a", 0.0),
                    "defensive_vulnerability_a": comeback_features(cur_m, events or [], stats, state_h, state_a).get("defensive_vulnerability_h", 0.0),
                },
                pressure_warning_a, pressure_warning_h,
            ),
        },
        "comeback_momentum": comeback_features(cur_m, events or [], stats, state_h, state_a),
        "score_transition_steps": steps,
        "scoreline_distribution": scoreline_probs,
        "scoreline_distribution_mass": round(sum(scoreline_dist.values()), 12),
        "scoreline_expected_goals_h": lam_h_rem,
        "scoreline_expected_goals_a": lam_a_rem,
        "hazard_integral_accumulator_h": round(expected_h, 6),
        "hazard_integral_accumulator_a": round(expected_a, 6),
        "projected_score_state_probs": {
            "home_leading": round(p_home_lead, 4),
            "level": round(p_level, 4),
            "away_leading": round(p_away_lead, 4),
        },
    }
    return lam_h_rem, lam_a_rem, meta_extra


async def _resolve_espn_team_id(
    client: httpx.AsyncClient,
    league_slug: str,
    team_name: str,
) -> str:
    if not team_name or not league_slug or league_slug == "db_fallback":
        return ""
    cache_key = f"{league_slug}:{normalize_team_key(team_name)}"
    now_utc = datetime.now(timezone.utc)
    cached = _TEAM_ID_CACHE.get(cache_key)
    if cached:
        ttl = _TEAM_ID_CACHE_POSITIVE_TTL if cached[1] else _TEAM_ID_CACHE_NEGATIVE_TTL
        if now_utc - cached[0] < ttl:
            return cached[1]
    resolved = ""
    successful_roster_response = False
    try:
        # Some lower-division competitions are split into groups. ESPN's default
        # teams list can omit an entire group, so probe the documented group
        # variants only when the default roster does not contain this club.
        for query in espn_team_lookup_query_variants(league_slug):
            url = f"{ESPN_BASE}/{league_slug}/teams?{query}"
            try:
                resp = await client.get(url, timeout=5.0, headers=ESPN_HEADERS)
                if resp.status_code != 200:
                    continue
                successful_roster_response = True
                resolved = resolve_espn_team_id_from_payload(resp.json(), team_name)
                if resolved:
                    break
            except Exception:
                continue
    except Exception:
        resolved = ""
    # Do not convert a temporary provider/network failure into a 10-minute
    # negative team-identity cache entry.
    if resolved or successful_roster_response:
        _TEAM_ID_CACHE[cache_key] = (now_utc, resolved)
    if len(_TEAM_ID_CACHE) > 4000:
        stale = [
            key for key, (cached_at, value) in _TEAM_ID_CACHE.items()
            if now_utc - cached_at > (
                _TEAM_ID_CACHE_POSITIVE_TTL if value else _TEAM_ID_CACHE_NEGATIVE_TTL
            )
        ]
        for key in stale:
            _TEAM_ID_CACHE.pop(key, None)
    return resolved


def compute_context_weighted_form_stats(
    completed_matches: List[Dict[str, Any]],
    target_league_slug: str,
    target_is_home: bool,
    target_dt: datetime,
    ratings_map: Optional[Dict[str, Dict[str, Any]]] = None,
    half_life_days: float = 35.0,
    neutral_site: bool = False,
) -> Dict[str, Any]:
    if not completed_matches:
        return {
            "has_data": False,
            "last_match_str": "暂无官方近期完赛记录",
            "recent_lines": [],
            "avg_gf": None,
            "avg_ga": None,
            "win_rate": None,
        }

    w_sum = 0.0
    gf_w_sum = 0.0
    ga_w_sum = 0.0
    pts_w_sum = 0.0
    lines: List[str] = []
    h_days = max(7.0, float(half_life_days))
    elo_meta = (ratings_map or {}).get("_global_elo") or {}
    elo_aliases = elo_meta.get("aliases") or {}
    opponent_rating_lookup = build_team_record_lookup(
        ratings_map,
        aliases={
            **((ratings_map or {}).get("_team_aliases") or {}),
            **elo_aliases,
        },
    )
    elo_match_snapshots = elo_meta.get("match_snapshots") or {}
    alias_lookup = {
        normalize_team_key(alias): normalize_team_key(canonical)
        for alias, canonical in {
            **((ratings_map or {}).get("_team_aliases") or {}),
            **elo_aliases,
        }.items()
        if normalize_team_key(alias) and normalize_team_key(canonical)
    }

    def _canonical_elo_team_key(value: Any) -> str:
        key = normalize_team_key(value)
        return alias_lookup.get(key) or key

    opponent_strength_coverage = 0
    global_elo_opponents_used = 0
    global_elo_snapshot_matches_used = 0
    global_elo_snapshot_matches_missing = 0
    global_elo_snapshot_details: List[Dict[str, Any]] = []

    for m in completed_matches[:5]:
        gf = float(m["gf"])
        ga = float(m["ga"])
        ev_dt: datetime = m["dt"]
        ev_slug: str = m.get("slug") or ""
        ev_is_home: bool = bool(m.get("is_home"))
        opp_name: str = m.get("opp_name") or ""
        rot_cnt: Optional[int] = m.get("rotated_count")
        has_red: bool = bool(m.get("has_red"))

        comp_w = recent_competition_weight(target_league_slug, ev_slug)

        opp_rec = opponent_rating_lookup.get(normalize_team_key(opp_name)) or {}
        local_matches = max(0, int(opp_rec.get("matches_learned") or 0))
        local_reliability = local_matches / (local_matches + 5.0) if local_matches else 0.0

        # Resolve the fixture's exact pre-kickoff Elo snapshot. Never substitute
        # the opponent's current Elo: that would leak later results into history.
        own_name = str(m.get("team_name") or "")
        if ev_is_home:
            historical_home = _canonical_elo_team_key(own_name)
            historical_away = _canonical_elo_team_key(opp_name)
        else:
            historical_home = _canonical_elo_team_key(opp_name)
            historical_away = _canonical_elo_team_key(own_name)
        snapshot_key = historical_match_snapshot_key(
            ev_dt, historical_home, historical_away
        )
        historical_snapshot = elo_match_snapshots.get(snapshot_key) if snapshot_key else None
        opp_elo_rec = {}
        if isinstance(historical_snapshot, dict):
            global_elo_snapshot_matches_used += 1
            opp_elo_rec = (
                historical_snapshot.get("away") if ev_is_home
                else historical_snapshot.get("home")
            ) or {}
        else:
            global_elo_snapshot_matches_missing += 1

        elo_strength, elo_reliability = team_strength_factor_from_elo(
            opp_elo_rec if historical_snapshot else None, target_date=ev_dt
        )
        # A dated pre-match Elo snapshot takes precedence when it has evidence.
        # Local attack/defence ratings remain the fallback when the fixture cannot
        # be matched to the historical Elo replay.
        use_global_elo = bool(historical_snapshot) and elo_reliability > 0.0

        if use_global_elo:
            # Overall Elo is a safe fallback when no mature local attack/defence
            # profile exists. Strong opponents make a scored goal more valuable
            # and a conceded goal less damaging; weak opponents do the reverse.
            opp_strength = clamp(elo_strength, 0.70, 1.35)
            strength_scale = clamp(math.sqrt(opp_strength), 0.85, 1.15)
            eff_gf = gf * strength_scale
            eff_ga = ga / strength_scale
            global_elo_opponents_used += 1
        else:
            opp_atk = clamp(float(opp_rec.get("attack_strength") or 1.0), 0.70, 1.45)
            opp_def_weak = clamp(float(opp_rec.get("defense_weakness") or 1.0), 0.70, 1.45)
            opp_strength = clamp(0.5 * (opp_atk + opp_def_weak), 0.70, 1.35)
            cross_weak_opp = (ev_slug != target_league_slug) and (opp_strength < 0.90)
            gf_scale = 0.88 if cross_weak_opp else 1.0
            eff_gf = gf * gf_scale * clamp(1.0 / math.sqrt(opp_def_weak), 0.85, 1.15)
            eff_ga = ga * clamp(1.0 / math.sqrt(opp_atk), 0.85, 1.15)

        if local_reliability > 0.0 or elo_reliability > 0.0:
            opponent_strength_coverage += 1
        if historical_snapshot:
            global_elo_snapshot_details.append({
                "match_date": ev_dt.isoformat(),
                "opponent": opp_name,
                "opponent_pre_match_elo": opp_elo_rec.get("rating"),
                "opponent_matches_before_fixture": int(opp_elo_rec.get("matches") or 0),
                "elo_reliability": round(elo_reliability, 4),
                "used_for_adjustment": bool(use_global_elo),
                "adjustment_source": "historical_elo" if use_global_elo else "local_profile_fallback",
            })
        opp_w = clamp(0.80 + 0.20 * opp_strength, 0.75, 1.15)

        # A provider-confirmed neutral fixture has no home/away venue match;
        # prior home and away performances are therefore weighted equally.
        venue_w = 1.0 if neutral_site else (1.08 if (ev_is_home == target_is_home) else 0.92)

        days_ago = max(0.0, (target_dt - ev_dt).total_seconds() / 86400.0)
        time_w = math.pow(2.0, -days_ago / h_days)

        rot_w = 0.82 if (rot_cnt is not None and rot_cnt >= 5) else 1.0
        anom_w = 0.65 if has_red else 1.0

        total_w = max(0.05, comp_w * opp_w * venue_w * time_w * rot_w * anom_w)

        pts = 1.0 if gf > ga else (0.5 if gf == ga else 0.0)
        w_sum += total_w
        gf_w_sum += eff_gf * total_w
        ga_w_sum += eff_ga * total_w
        pts_w_sum += pts * total_w
        lines.append(m["line"])

    return {
        "has_data": True,
        "last_match_str": completed_matches[0]["line"],
        "recent_lines": lines,
        "avg_gf": round(gf_w_sum / w_sum, 2),
        "avg_ga": round(ga_w_sum / w_sum, 2),
        "win_rate": round(pts_w_sum / w_sum, 3),
        "opponent_strength_coverage": opponent_strength_coverage,
        "global_elo_opponents_used": global_elo_opponents_used,
        "global_elo_snapshot_matches_used": global_elo_snapshot_matches_used,
        "global_elo_snapshot_matches_missing": global_elo_snapshot_matches_missing,
        "global_elo_snapshot_details": global_elo_snapshot_details,
    }


async def fetch_team_recent_form(
    client: httpx.AsyncClient,
    league_slug: str,
    team_id: str,
    team_name: str,
    before_iso: str,
    target_is_home: bool = True,
    neutral_site: bool = False,
    ratings_map: Optional[Dict[str, Dict[str, Any]]] = None,
    existing_matches: Optional[Dict[str, dict]] = None,
    existing_snaps: Optional[Dict[str, List[dict]]] = None,
    membership_league: Optional[str] = None,
    membership_namespace: Optional[str] = None,
    membership_observed_at: Optional[str] = None,
) -> Dict[str, Any]:
    empty_res: Dict[str, Any] = {
        "has_data": False,
        "last_match_str": "暂无官方近期完赛记录",
        "recent_lines": [],
        "avg_gf": None,
        "avg_ga": None,
        "win_rate": None,
    }
    # Database history is also a valid source when ESPN cannot resolve the
    # competition/team. Do not return early: that would silently force every
    # affected club back to the same league-average lambdas.
    use_espn = bool(league_slug and league_slug != "db_fallback")
    resolved_id = str(team_id or "").strip()
    if use_espn and not resolved_id:
        resolved_id = await _resolve_espn_team_id(client, league_slug, team_name)
    use_espn = use_espn and bool(resolved_id)

    cutoff_dt = _parse_iso_utc(before_iso)

    def _parse_score(sc_obj: Any) -> Optional[int]:
        if isinstance(sc_obj, dict):
            raw = sc_obj.get("value") if sc_obj.get("value") is not None else sc_obj.get("displayValue")
        else:
            raw = sc_obj
        if raw is None or str(raw).strip() == "":
            return None
        try:
            return int(float(str(raw).strip()))
        except ValueError:
            return None

    # Query the target competition plus configured domestic tiers first. The
    # current fixture's team ID is authoritative inside its own competition
    # namespace, so that feed must not be made dependent on a second name lookup.
    # Query ESPN's cross-competition /all schedule last: it fills domestic and
    # lower-division history without letting an unclassified copy shadow a
    # better-labelled event from a competition-specific feed.
    slugs_to_check = (
        list(dict.fromkeys([*related_recent_schedule_slugs(league_slug), "all"]))
        if use_espn else []
    )
    seen_ids = set()
    completed: List[Dict[str, Any]] = []
    latest_domestic: Optional[Tuple[datetime, str, str]] = None
    latest_domestic_source = ""

    async def _fetch_schedule_events(
        slg: str,
    ) -> Tuple[str, List[Dict[str, Any]], str, bool]:
        # ESPN can expose a club under a competition-specific team ID. The ID
        # from a cup fixture is therefore not assumed to be valid in every
        # domestic-tier namespace (notably esp.3). Resolve the club inside each
        # schedule namespace before requesting its recent results.
        # A team ID supplied by the target fixture (or by another
        # competition namespace) is NOT proof that the club belongs to this
        # league. Only a successful exact-name lookup in this namespace can
        # establish active-roster membership. The /all feed remains useful for
        # cross-competition history, but its events are individually checked
        # against competitor names below and never establish a domestic tier.
        if slg == "all":
            # Prefer a name-resolved /all ID. If ESPN's global roster omits a
            # club (common for cross-competition participants), use the ID from
            # the current fixture only as a candidate. Every returned event is
            # still required to pass find_matching_team_competitor() below, so
            # a reused numeric ID can never contribute another club's results.
            schedule_team_id = await _resolve_espn_team_id(
                client, "all", team_name
            )
            if not schedule_team_id and resolved_id:
                schedule_team_id = resolved_id
                print("[RECENT_FORM_ALL_ID_CANDIDATE]", {
                    "team": team_name,
                    "fixture_namespace": league_slug,
                    "candidate_team_id": schedule_team_id,
                    "name_verification_required": True,
                }, flush=True)
            roster_verified = False
        elif slg == league_slug and resolved_id:
            # This is the exact namespace from which the current fixture was
            # fetched. Reuse its provider team ID rather than issuing another
            # roster lookup that can transiently fail and erase valid form.
            schedule_team_id = resolved_id
            roster_verified = bool(elo_league_for_schedule_slug(slg))
        else:
            league_specific_id = await _resolve_espn_team_id(client, slg, team_name)
            if not league_specific_id:
                return slg, [], "", False
            schedule_team_id = league_specific_id
            roster_verified = bool(elo_league_for_schedule_slug(slg))

        if not schedule_team_id:
            return slg, [], "", False

        cache_key = f"{slg}:{schedule_team_id}"
        now_utc = datetime.now(timezone.utc)
        cached = _TEAM_SCHEDULE_CACHE.get(cache_key)
        if cached and now_utc - cached[0] < _TEAM_SCHEDULE_CACHE_TTL:
            return slg, cached[1], schedule_team_id, roster_verified

        cache_lock = _TEAM_SCHEDULE_CACHE_LOCKS.setdefault(cache_key, asyncio.Lock())
        async with cache_lock:
            now_utc = datetime.now(timezone.utc)
            cached = _TEAM_SCHEDULE_CACHE.get(cache_key)
            if cached and now_utc - cached[0] < _TEAM_SCHEDULE_CACHE_TTL:
                return slg, cached[1], schedule_team_id, roster_verified
            try:
                url = f"{ESPN_BASE}/{slg}/teams/{schedule_team_id}/schedule"
                resp = await client.get(url, timeout=6.0, headers=ESPN_HEADERS)
                if resp.status_code != 200:
                    print("[RECENT_FORM_SCHEDULE_HTTP_ERROR]", {
                        "team": team_name, "league": slg,
                        "status": resp.status_code,
                    }, flush=True)
                    return slg, [], schedule_team_id, roster_verified
                payload = resp.json()
                events = payload.get("events") or []
                # Never cache an empty schedule response. ESPN can briefly return
                # HTTP 200 with an empty events array during feed propagation;
                # caching that response suppresses all recent-form evidence for
                # the full cache TTL and makes unrelated fixtures collapse to
                # identical league-average lambdas. A later match refresh should
                # retry the provider instead of treating "empty" as authoritative.
                if events:
                    _TEAM_SCHEDULE_CACHE[cache_key] = (now_utc, events)
                else:
                    print(
                        "[RECENT_FORM_EMPTY_SCHEDULE]",
                        {"league": slg, "team_id": schedule_team_id,
                         "team": team_name, "cache_skipped": True},
                    )
                if len(_TEAM_SCHEDULE_CACHE) > 2000:
                    stale_keys = [
                        key for key, (cached_at, _) in _TEAM_SCHEDULE_CACHE.items()
                        if now_utc - cached_at >= _TEAM_SCHEDULE_CACHE_TTL
                    ]
                    for stale_key in stale_keys:
                        _TEAM_SCHEDULE_CACHE.pop(stale_key, None)
                        _TEAM_SCHEDULE_CACHE_LOCKS.pop(stale_key, None)
                return slg, events, schedule_team_id, roster_verified
            except Exception as schedule_exc:
                print("[RECENT_FORM_SCHEDULE_ERROR]", {
                    "team": team_name, "league": slg,
                    "error": str(schedule_exc)[:200],
                }, flush=True)
                return slg, [], schedule_team_id, roster_verified

    schedule_payloads = await asyncio.gather(
        *(_fetch_schedule_events(slg) for slg in slugs_to_check)
    )
    schedule_labels = {
        "esp.1": "西甲", "esp.2": "西乙", "esp.3": "西协甲",
        "eng.1": "英超", "eng.2": "英冠", "eng.3": "英甲",
        "eng.4": "英乙", "eng.5": "英格兰全国联赛",
        "ita.1": "意甲", "ita.2": "意乙",
        "ger.1": "德甲", "ger.2": "德乙",
        "fra.1": "法甲", "fra.2": "法乙",
        "uefa.champions": "欧冠", "uefa.europa": "欧联",
    }

    # A team appearing in a provider's /teams response is NOT sufficient
    # proof that it currently belongs to that domestic division. Some ESPN
    # namespaces expose cross-competition participants and IDs can be reused.
    # Establish current division only from the actual competition attached to
    # an identified fixture (past or scheduled), never from the lookup namespace.
    roster_lookup_at = datetime.now(timezone.utc)
    allow_current_roster_evidence = cutoff_dt >= roster_lookup_at - timedelta(hours=12)
    for slg, events, schedule_team_id, _roster_verified in schedule_payloads:
        for ev in events:
            ev_id = str(ev.get("id") or "")
            if not ev_id or ev_id in seen_ids:
                continue

            comps = ev.get("competitions") or []
            if not comps:
                continue
            comp = comps[0]
            ev_date_str = str(ev.get("date") or comp.get("date") or "")
            if not ev_date_str:
                continue
            ev_dt = _parse_iso_utc(ev_date_str)
            competitors = comp.get("competitors") or []
            if len(competitors) < 2:
                continue

            # Team IDs are not globally unique across ESPN competition
            # namespaces. Confirm the requested club by competitor identity.
            my_c = find_matching_team_competitor(competitors, team_name)
            if my_c is None:
                continue

            # Always classify from the event's actual competition metadata,
            # even when the schedule was requested through a league namespace.
            # The requested slug is only a form-source fallback; it must never
            # overwrite a contradictory or missing event competition label.
            actual_event_slug, actual_competition_label = (
                schedule_event_competition_slug(ev, fallback_slug="")
            )
            # Missing competition metadata must not erase a verified result.
            # For a competition-specific feed, keep its namespace only as a
            # form-weight hint. For /all, mark the event unclassified and give
            # it neutral cross-competition weight. In both cases, leave the
            # actual label empty so it can NEVER create a domestic-tier claim.
            if actual_event_slug:
                event_slug = actual_event_slug
            else:
                event_slug = slg if slg != "all" else "unclassified"
            seen_ids.add(ev_id)
            actual_domestic_league = (
                elo_league_for_schedule_slug(actual_event_slug)
                if actual_event_slug and actual_competition_label else None
            )

            # Current/future scheduled fixtures are valid membership evidence
            # only for live predictions and only when their actual competition
            # label identifies a domestic league. A cup fixture is never a
            # domestic-tier assignment.
            if actual_domestic_league:
                age_days = abs((cutoff_dt - ev_dt).total_seconds()) / 86400.0
                if age_days <= 180.0 and (
                    ev_dt < cutoff_dt or allow_current_roster_evidence
                ):
                    assignment_dt = ev_dt if ev_dt < cutoff_dt else cutoff_dt
                    if latest_domestic is None or assignment_dt >= latest_domestic[0]:
                        latest_domestic = (
                            assignment_dt, actual_domestic_league, actual_event_slug
                        )
                        latest_domestic_source = (
                            "actual_scheduled_domestic_fixture"
                            if ev_dt >= cutoff_dt else "actual_completed_domestic_fixture"
                        )

            # Only completed events enter the form window.
            st_state = str(((comp.get("status") or {}).get("type") or {}).get("state") or "").lower()
            if st_state != "post" or ev_dt >= cutoff_dt:
                continue
            opp_c = next((x for x in competitors if x is not my_c), None)
            if not my_c or not opp_c:
                continue

            gf = _parse_score(my_c.get("score"))
            ga = _parse_score(opp_c.get("score"))
            if gf is None or ga is None:
                continue
            if my_c.get("winner") is True and gf < ga:
                gf, ga = ga, gf
            elif opp_c.get("winner") is True and gf > ga:
                gf, ga = ga, gf

            opp_name = str((opp_c.get("team") or {}).get("displayName") or "对手")
            is_home = my_c.get("homeAway") == "home"
            venue_cn = "主场" if is_home else "客场"
            date_short = ev_dt.strftime("%m-%d")
            event_competition_label = actual_competition_label
            lg_label = (
                schedule_labels.get(event_slug)
                or event_competition_label
                or "未分类赛事"
            )

            if gf > ga:
                verdict = f"{team_name}{venue_cn}赢球（{team_name}进{gf}球，{opp_name}进{ga}球，{team_name} {gf}:{ga} 击败 {opp_name}）"
            elif gf < ga:
                verdict = f"{team_name}{venue_cn}输球（{team_name}进{gf}球，{opp_name}进{ga}球，{team_name} {gf}:{ga} 不敌 {opp_name}）"
            else:
                verdict = f"{team_name}{venue_cn}战平（双方各进{gf}球，{team_name} {gf}:{ga} 战平 {opp_name}）"

            has_red = False
            rot_cnt = None
            db_m = (existing_matches or {}).get(f"espn_{ev_id}") or (existing_matches or {}).get(ev_id)
            if db_m:
                snaps = (existing_snaps or {}).get(db_m["match_id"]) or []
                for snap in snaps:
                    meta = (snap.get("top_scores") or {}).get("_dfis_meta") or {}
                    if int(meta.get("red_h") or 0) > 0 or int(meta.get("red_a") or 0) > 0:
                        has_red = True
                    rc = meta.get("home_rotation_count") if is_home else meta.get("away_rotation_count")
                    if rc is not None:
                        rot_cnt = rc

            completed.append({
                "dt": ev_dt,
                "line": f"[{date_short} {lg_label}] {verdict}",
                "gf": gf,
                "ga": ga,
                "slug": event_slug,
                "is_home": is_home,
                "opp_name": opp_name,
                "team_name": team_name,
                "match_id": str((db_m or {}).get("match_id") or f"espn_{ev_id}"),
                "source": "espn",
                "rotated_count": rot_cnt,
                "has_red": has_red,
            })
            # Current-division assignment was already derived above from
            # the event's explicit competition label, not its request namespace.

    # Canonical team-match facts are the durable DFIS source of truth.
    # ESPN IDs are namespace-scoped and must never be used as canonical team IDs.
    # Resolve by canonical name, then read the team's own fact rows directly.
    facts_rows_used = 0
    try:
        team_resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/teams",
            params={"select": "team_id,canonical_name",
                    "canonical_name": f"eq.{team_name}", "limit": "2"},
            headers=supa_headers(), timeout=6.0,
        )
        team_resp.raise_for_status()
        canonical_rows = team_resp.json() if team_resp.content else []
        canonical_team_id = (
            str(canonical_rows[0].get("team_id"))
            if isinstance(canonical_rows, list) and len(canonical_rows) == 1
            else ""
        )
        if canonical_team_id:
            facts_resp = await client.get(
                f"{SUPABASE_URL}/rest/v1/dfis_team_match_facts",
                params={
                    "select": "match_id,kickoff_at,side,goals_for,goals_against,xg_for,xg_against,statistics",
                    "team_id": f"eq.{canonical_team_id}",
                    "kickoff_at": f"lt.{before_iso}",
                    "order": "kickoff_at.desc",
                    "limit": "30",
                },
                headers=supa_headers(), timeout=8.0,
            )
            facts_resp.raise_for_status()
            fact_rows = facts_resp.json() if facts_resp.content else []
            for fact in fact_rows if isinstance(fact_rows, list) else []:
                fact_dt = _parse_iso_utc(str(fact.get("kickoff_at") or ""))
                gf = _parse_score(fact.get("goals_for"))
                ga = _parse_score(fact.get("goals_against"))
                fact_match_id = str(fact.get("match_id") or "")
                if not fact_dt or gf is None or ga is None or not fact_match_id:
                    continue
                if fact_match_id in {str(x.get("match_id")) for x in completed}:
                    continue
                side = str(fact.get("side") or "").lower()
                is_home_fact = side in ("home", "h", "主", "主队")
                stats = fact.get("statistics") if isinstance(fact.get("statistics"), dict) else {}
                completed.append({
                    "dt": fact_dt,
                    "line": f"[DFIS事实库] {team_name}{'主场' if is_home_fact else '客场'} {gf}:{ga}",
                    "gf": gf, "ga": ga,
                    "slug": "dfis_team_match_facts",
                    "is_home": is_home_fact,
                    "opp_name": "历史对手",
                    "team_name": team_name,
                    "match_id": fact_match_id,
                    "source": "dfis_team_match_facts",
                    "rotated_count": None,
                    "has_red": False,
                    "xg_for": fact.get("xg_for"),
                    "xg_against": fact.get("xg_against"),
                    "statistics": stats,
                })
                facts_rows_used += 1
    except Exception as facts_exc:
        print("[DFIS_TEAM_FACTS_RECENT_FORM_ERROR]", {
            "team": team_name, "error": str(facts_exc)[:240]
        })

    # Always merge the stored DFIS result window, even when ESPN already
    # returned five matches. Otherwise a newer domestic result may be omitted
    # merely because five older continental fixtures were available.
    db_rows_used = 0
    alias_map = ((ratings_map or {}).get("_global_elo") or {}).get("aliases") or {}

    def _recent_team_key(value: Any) -> str:
        key = normalize_team_key(value)
        return normalize_team_key(alias_map.get(key) or key)

    target_name = _recent_team_key(team_name)
    seen_fixtures = {
        recent_fixture_key(x["dt"], x.get("opp_name"), x["gf"], x["ga"])
        for x in completed
    }
    seen_match_ids = {
        str(x.get("match_id")) for x in completed if x.get("match_id")
    }
    for db_id, row in (existing_matches or {}).items():
        if str(row.get("status") or "").upper() != "FINISHED":
            continue
        row_date = row.get("match_date")
        if not row_date:
            continue
        row_dt = _parse_iso_utc(str(row_date))
        if row_dt >= cutoff_dt:
            continue
        home_name = str(row.get("home_team") or "").strip()
        away_name = str(row.get("away_team") or "").strip()
        # Supabase history may use a legal club suffix (e.g. "Arosa SC")
        # while the fixture provider uses the short display name ("Arosa").
        # Accept only full-name/legal-suffix equivalence; never substring-match.
        is_home = (
            _recent_team_key(home_name) == target_name
            or team_names_equivalent(home_name, team_name)
        )
        is_away = (
            _recent_team_key(away_name) == target_name
            or team_names_equivalent(away_name, team_name)
        )
        if not is_home and not is_away:
            continue
        gf = _parse_score(row.get("home_score") if is_home else row.get("away_score"))
        ga = _parse_score(row.get("away_score") if is_home else row.get("home_score"))
        if gf is None or ga is None:
            continue
        opp_name = away_name if is_home else home_name
        row_match_id = str(row.get("match_id") or db_id)
        fixture_key = recent_fixture_key(row_dt, opp_name, gf, ga)
        if row_match_id in seen_match_ids or fixture_key in seen_fixtures:
            continue
        seen_fixtures.add(fixture_key)
        seen_match_ids.add(row_match_id)
        has_red = False
        rot_cnt = None
        for snap in (existing_snaps or {}).get(row_match_id, []):
            meta = (snap.get("top_scores") or {}).get("_dfis_meta") or {}
            if int(meta.get("red_h") or 0) > 0 or int(meta.get("red_a") or 0) > 0:
                has_red = True
            rc = meta.get("home_rotation_count") if is_home else meta.get("away_rotation_count")
            if rc is not None:
                rot_cnt = rc

        stored_competition = str(row.get("league") or "")
        stored_slug = competition_slug_from_label(
            stored_competition, target_date=row_dt
        ) or "db_history"
        venue_cn = "主场" if is_home else "客场"
        completed.append({
            "dt": row_dt,
            "line": f"[DFIS历史·{stored_competition or '已存档赛事'}] {team_name}{venue_cn} {gf}:{ga} {opp_name}",
            "gf": gf, "ga": ga, "slug": stored_slug,
            "is_home": is_home, "opp_name": opp_name,
            "team_name": team_name,
            "match_id": row_match_id, "source": "dfis_history",
            "rotated_count": rot_cnt, "has_red": has_red,
        })
        db_rows_used += 1
        current_elo_league = elo_league_for_schedule_slug(stored_slug)
        if current_elo_league and (
            latest_domestic is None or row_dt > latest_domestic[0]
        ):
            latest_domestic = (row_dt, current_elo_league, stored_slug)
            latest_domestic_source = "stored_domestic_fixture"

    # A season-scoped, provider-observed domestic membership is the durable
    # fallback for a club seen first in a cup or UEFA fixture. It is valid only
    # for the same European season and only while the observation is fresh.
    if (allow_current_roster_evidence and membership_league
            and membership_namespace and membership_observed_at):
        membership_dt = _parse_iso_utc(str(membership_observed_at))
        if is_recent_domestic_assignment_fresh(
            membership_dt, cutoff_dt, max_age_days=180
        ):
            if latest_domestic is None or membership_dt >= latest_domestic[0]:
                latest_domestic = (
                    membership_dt, membership_league, membership_namespace
                )
                latest_domestic_source = "canonical_team_season_membership"

    # Last-resort dated 2026/27 registry. Real schedule evidence and persisted
    # provider memberships always take precedence over this static fallback.
    if allow_current_roster_evidence and latest_domestic is None:
        registry_league = current_domestic_elo_league_for_team(team_name, cutoff_dt)
        if registry_league:
            latest_domestic = (
                cutoff_dt, registry_league, "current_season_official_roster"
            )
            latest_domestic_source = "official_current_season_roster_registry"

    if not completed:
        if latest_domestic is None:
            print("[RECENT_FORM_NO_MATCHES]", {
                "team": team_name,
                "target_league": league_slug,
                "target_team_id_available": bool(resolved_id),
                "schedule_namespaces": slugs_to_check,
                "schedule_events": sum(len(events) for _, events, _, _ in schedule_payloads),
                "dfis_team_match_facts_used": facts_rows_used,
                "dfis_history_matches_used": db_rows_used,
            }, flush=True)
            return empty_res
        # Keep verified current-division roster evidence even when the provider
        # has no completed match rows for this club yet.
        result = dict(empty_res)
    else:
        completed.sort(key=lambda x: x["dt"], reverse=True)
        result = compute_context_weighted_form_stats(
            completed_matches=completed[:5],
            target_league_slug=league_slug,
            target_is_home=target_is_home,
            target_dt=cutoff_dt,
            ratings_map=ratings_map,
            neutral_site=neutral_site,
        )
    result["matches_used"] = min(5, len(completed))
    has_espn_rows = any(x.get("source") == "espn" for x in completed)
    result["source"] = (
        "espn+dfis_history" if db_rows_used and has_espn_rows
        else ("dfis_history" if db_rows_used else "espn")
    )
    result["db_history_matches_used"] = db_rows_used
    result["dfis_team_match_facts_used"] = facts_rows_used
    result["source_competitions"] = sorted({
        str(row.get("slug") or "") for row in completed if row.get("slug")
    })
    result["candidate_matches_before_top5"] = len(completed)
    if latest_domestic is not None:
        result["latest_domestic_league_slug"] = latest_domestic[2]
        result["latest_domestic_match_date"] = latest_domestic[0].isoformat()
        result["latest_domestic_assignment_source"] = (
            latest_domestic_source or "completed_domestic_fixture"
        )
        result["current_league_assignment_fresh"] = is_recent_domestic_assignment_fresh(
            latest_domestic[0], cutoff_dt, max_age_days=180
        )
        if result["current_league_assignment_fresh"]:
            result["latest_domestic_elo_league"] = latest_domestic[1]
    if int(result.get("matches_used") or 0) < 3:
        print("[RECENT_FORM_LOW_COVERAGE]", {
            "team": team_name,
            "target_league": league_slug,
            "matches_used": result.get("matches_used", 0),
            "source": result.get("source"),
            "espn_schedule_events": sum(len(events) for _, events, _, _ in schedule_payloads),
            "dfis_team_match_facts_used": facts_rows_used,
            "dfis_history_matches_used": db_rows_used,
            "source_competitions": result.get("source_competitions") or [],
        }, flush=True)
    return result


def _strip_html(raw: str) -> str:
    txt = html.unescape(raw or "")
    txt = re.sub(r"<[^>]+>", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def _parse_espn_league_injury_payload(payload: Any, source_slug: str) -> List[Dict[str, Any]]:
    """Parse ESPN's league-wide soccer injury report into named team/player rows."""
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        rows = None
        for key in ("injuries", "teams", "items", "entries"):
            candidate = payload.get(key)
            if isinstance(candidate, list):
                rows = candidate
                break
        if rows is None:
            rows = []
    else:
        rows = []

    parsed: List[Dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        team_obj = row.get("team") or {}
        if not isinstance(team_obj, dict):
            team_obj = {}
        team_name = str(
            team_obj.get("displayName") or team_obj.get("display_name")
            or row.get("displayName") or row.get("display_name")
            or row.get("teamName") or row.get("team_name") or ""
        ).strip()
        items = row.get("injuries")
        if not isinstance(items, list):
            items = [row] if (row.get("athlete") or row.get("player")) else []
        for item in items:
            if not isinstance(item, dict):
                continue
            athlete = item.get("athlete") or item.get("player") or {}
            if not isinstance(athlete, dict):
                athlete = {}
            athlete_name = str(
                athlete.get("displayName") or athlete.get("display_name")
                or athlete.get("fullName") or athlete.get("shortName")
                or item.get("displayName") or item.get("display_name")
                or item.get("athleteName") or item.get("athlete_name") or item.get("name") or ""
            ).strip()
            status_obj = item.get("status")
            if isinstance(status_obj, dict):
                status = str(
                    status_obj.get("displayName") or status_obj.get("name")
                    or status_obj.get("type") or ""
                ).strip()
            else:
                status = str(status_obj or (item.get("fantasy") or {}).get("status") or "").strip()
            if not team_name or not athlete_name or not status:
                continue
            position_obj = athlete.get("position") or item.get("position") or {}
            position = (
                position_obj.get("abbreviation") or position_obj.get("displayName")
                if isinstance(position_obj, dict) else position_obj
            )
            injury_type = item.get("type") or {}
            if isinstance(injury_type, dict):
                injury_type = injury_type.get("description") or injury_type.get("name") or injury_type.get("abbreviation")
            parsed.append({
                "team_name": team_name,
                "athlete_name": athlete_name,
                "athlete_id": str(athlete.get("id") or item.get("athleteId") or "").strip(),
                "position": str(position or ""),
                "status": status,
                "injury_type": str(injury_type or ""),
                "details": str(item.get("details") or item.get("detail") or item.get("location") or ""),
                "date": item.get("date"),
                "source": f"espn_league_injuries:{source_slug}",
            })
    return parsed


async def _fetch_espn_league_injury_report(
    client: httpx.AsyncClient,
    league_slug: str,
) -> List[Dict[str, Any]]:
    """Fetch/cache ESPN's league-wide injury report; empty soccer feeds stay unknown."""
    slug = str(league_slug or "").strip()
    if not slug:
        return []
    now = datetime.now(timezone.utc)
    cached = _INJURY_REPORT_CACHE.get(slug)
    if cached and now - cached[0] < _INJURY_REPORT_CACHE_TTL:
        return cached[1]
    records: List[Dict[str, Any]] = []
    try:
        response = await client.get(
            f"{ESPN_BASE}/{slug}/injuries",
            timeout=5.0,
            headers=ESPN_HEADERS,
        )
        if response.status_code == 200:
            records = _parse_espn_league_injury_payload(response.json(), slug)
    except Exception:
        records = []
    _INJURY_REPORT_CACHE[slug] = (now, records)
    if len(_INJURY_REPORT_CACHE) > 80:
        stale = [
            key for key, (cached_at, _) in _INJURY_REPORT_CACHE.items()
            if now - cached_at >= _INJURY_REPORT_CACHE_TTL
        ]
        for key in stale:
            _INJURY_REPORT_CACHE.pop(key, None)
    return records


def _injury_report_league_slugs(
    league_slug: str,
    home_form: Optional[Dict[str, Any]],
    away_form: Optional[Dict[str, Any]],
) -> List[str]:
    """Resolve at most two verified domestic league injury feeds for the clubs."""
    domestic_slugs = {
        slug for values in DOMESTIC_SCHEDULE_SLUGS.values() for slug in values
    }
    reverse = {
        league_name: slug
        for slug, league_name in SCHEDULE_SLUG_TO_ELO_LEAGUE.items()
        if slug in domestic_slugs
    }
    found: List[str] = []
    for form in (home_form or {}, away_form or {}):
        current_league = str(form.get("latest_domestic_elo_league") or "").strip()
        slug = reverse.get(current_league)
        if slug:
            found.append(slug)
    if found:
        return list(dict.fromkeys(found))[:2]

    # When a domestic league itself is the target competition, it is safe to
    # query that league's report. Cup/UEFA fixtures without a verified current
    # division do not guess a team's domestic league.
    if league_slug in domestic_slugs:
        return [league_slug]
    return []


async def fetch_pre_match_injury_context(
    client: httpx.AsyncClient,
    league_slug: str,
    home_team: str,
    away_team: str,
    home_form: Optional[Dict[str, Any]],
    away_form: Optional[Dict[str, Any]],
    box_stats: Dict[str, Any],
) -> Dict[str, Any]:
    """Join official ESPN injury rows to the two clubs by full team identity."""
    records = list(box_stats.get("espn_injury_records") or [])
    report_slugs = _injury_report_league_slugs(league_slug, home_form, away_form)
    report_batches = await asyncio.gather(*(
        _fetch_espn_league_injury_report(client, slug) for slug in report_slugs
    )) if report_slugs else []
    for batch in report_batches:
        records.extend(batch)

    # Deduplicate the match-summary and league report versions of the same injury.
    unique: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for item in records:
        if not isinstance(item, dict):
            continue
        team_name = str(item.get("team_name") or "").strip()
        player_name = str(item.get("athlete_name") or "").strip()
        if not team_name or not player_name:
            continue
        identity = str(item.get("athlete_id") or re.sub(r"[^a-z0-9]+", "", player_name.casefold()))
        unique[(re.sub(r"[^a-z0-9]+", "", team_name.casefold()), identity)] = item

    home_records: List[Dict[str, Any]] = []
    away_records: List[Dict[str, Any]] = []
    for item in unique.values():
        team_name = item.get("team_name") or ""
        if team_names_equivalent(home_team, team_name):
            home_records.append(item)
        elif team_names_equivalent(away_team, team_name):
            away_records.append(item)

    sources = sorted({str(item.get("source") or "") for item in unique.values() if item.get("source")})
    available = bool(home_records or away_records)
    return {
        "available": available,
        "source": ";".join(sources) if sources else ("espn_league_injuries_empty" if report_slugs else "espn_injury_feed_unavailable"),
        "report_slugs": report_slugs,
        "home": {"count": len(home_records), "players": home_records},
        "away": {"count": len(away_records), "players": away_records},
        "reported_total": len(unique),
        "unmatched_team_records": max(0, len(unique) - len(home_records) - len(away_records)),
    }


async def fetch_free_prematch_news(
    client: httpx.AsyncClient,
    home_team: str,
    away_team: str,
    league_slug: str = "",
    window_token: str = "3d",
) -> Tuple[str, str]:
    async def get_team_rss(t_name: str) -> List[str]:
        out: List[str] = []
        try:
            query = (
                f'"{t_name}" (injury OR injured OR "ruled out" OR doubtful OR squad OR lineup OR "press conference" OR training) '
                f'-transfer -rumor -signing -bid when:{window_token}'
            )
            rss_url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}&hl=en-US&gl=US&ceid=US:en"
            resp = await client.get(
                rss_url,
                timeout=6.0,
                headers={"User-Agent": ESPN_HEADERS["User-Agent"]},
            )
            if resp.status_code == 200 and resp.text:
                root = ET.fromstring(resp.text)
                for item in root.findall(".//item")[:6]:
                    title = (item.findtext("title") or "").strip()
                    pub_date = (item.findtext("pubDate") or "").strip()[:22]
                    desc = _strip_html(item.findtext("description") or "")
                    if title:
                        snippet = f" | 摘要：{desc[:120]}" if desc and desc.lower() not in title.lower() else ""
                        out.append(f"- [{pub_date}] {title}{snippet}")
        except Exception:
            pass
        return out

    async def get_espn_news_by_team() -> Tuple[List[str], List[str]]:
        h_out: List[str] = []
        a_out: List[str] = []
        if not league_slug or league_slug == "db_fallback":
            return h_out, a_out
        try:
            espn_news_url = f"{ESPN_BASE}/{league_slug}/news?limit=30"
            n_resp = await client.get(espn_news_url, timeout=6.0, headers=ESPN_HEADERS)
            if n_resp.status_code == 200:
                h_key = home_team.lower().split()[-1] if len(home_team.split()) > 1 else home_team.lower()
                a_key = away_team.lower().split()[-1] if len(away_team.split()) > 1 else away_team.lower()
                for art in n_resp.json().get("articles") or []:
                    hl = str(art.get("headline") or "").strip()
                    desc = str(art.get("description") or "").strip()
                    combined = f"{hl} {desc}".lower()
                    entry = f"- [ESPN] {hl}" + (f"：{desc[:130]}" if desc else "")
                    if len(h_key) >= 4 and h_key in combined and len(h_out) < 4:
                        h_out.append(entry)
                    if len(a_key) >= 4 and a_key in combined and len(a_out) < 4:
                        a_out.append(entry)
        except Exception:
            pass
        return h_out, a_out

    (h_rss, a_rss), (h_espn, a_espn) = await asyncio.gather(
        asyncio.gather(get_team_rss(home_team), get_team_rss(away_team)),
        get_espn_news_by_team(),
    )

    h_merged = list(dict.fromkeys(h_rss + h_espn))[:6]
    a_merged = list(dict.fromkeys(a_rss + a_espn))[:6]

    h_txt = "\n".join(h_merged) if h_merged else f"近时段暂无 {home_team} 新增外部突发消息"
    a_txt = "\n".join(a_merged) if a_merged else f"近时段暂无 {away_team} 新增外部突发消息"
    return h_txt, a_txt


def parse_delimited_ai_output(raw_text: str) -> Tuple[str, str, str, Dict[str, float]]:
    text = (raw_text or "").strip()
    long_part, short_part, sub_part, mod_part = "", "", "", ""

    m_long = re.search(r"===LONG===\s*(.*?)(?=\s*===SHORT===|\s*===SUB===|\s*===MOD===|$)", text, re.DOTALL)
    m_short = re.search(r"===SHORT===\s*(.*?)(?=\s*===LONG===|\s*===SUB===|\s*===MOD===|$)", text, re.DOTALL)
    m_sub = re.search(r"===SUB===\s*(.*?)(?=\s*===LONG===|\s*===SHORT===|\s*===MOD===|$)", text, re.DOTALL)
    m_mod = re.search(r"===MOD===\s*(.*?)(?=\s*===LONG===|\s*===SHORT===|\s*===SUB===|$)", text, re.DOTALL)

    if m_long:
        long_part = m_long.group(1).strip()
    if m_short:
        short_part = m_short.group(1).strip()
    if m_sub:
        sub_part = m_sub.group(1).strip()
    if m_mod:
        mod_part = m_mod.group(1).strip()

    if not long_part:
        long_part = re.sub(r"===(?:LONG|SHORT|SUB|MOD)===", "", text).strip()
    if not short_part and long_part:
        first_sentence = re.split(r"[。！？\n]", long_part)[0].strip()
        short_part = first_sentence[:36] + ("..." if len(first_sentence) > 36 else "")

    mods: Dict[str, float] = {}
    search_pool = mod_part if mod_part else text
    json_match = re.search(r"\{[^{}]*(?:home_mod|away_mod|total_goals_mod)[^{}]*\}", search_pool, re.DOTALL)
    if json_match:
        try:
            parsed_mod = json.loads(json_match.group(0))
            if "home_mod" in parsed_mod:
                mods["home_mod"] = round(clamp(float(parsed_mod["home_mod"]), 0.96, 1.04), 3)
            if "away_mod" in parsed_mod:
                mods["away_mod"] = round(clamp(float(parsed_mod["away_mod"]), 0.96, 1.04), 3)
            if "total_goals_mod" in parsed_mod:
                mods["total_goals_mod"] = round(clamp(float(parsed_mod["total_goals_mod"]), 0.98, 1.02), 3)
        except Exception:
            pass

    return long_part, short_part, sub_part, mods


async def _call_gemini_once(
    client: httpx.AsyncClient,
    prompt: str,
    use_search: bool,
    timeout_sec: float,
) -> Tuple[Optional[str], str]:
    payload: Dict[str, Any] = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.40,
            "maxOutputTokens": 2048,
        },
    }
    if use_search:
        payload["tools"] = [{"google_search": {}}]

    attempt_plan = [
        (GEMINI_PRIMARY_MODEL, 0.5),
        (GEMINI_FALLBACK_MODEL, 0.0),
    ]
    last_err = "UNKNOWN"

    for model_name, wait_after in attempt_plan:
        try:
            resp = await client.post(
                f"{GEMINI_BASE}/{model_name}:generateContent?key={GEMINI_API_KEY}",
                timeout=timeout_sec,
                headers={"Content-Type": "application/json"},
                json=payload,
            )
            if resp.status_code == 200:
                data = resp.json()
                parts = (
                    data.get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [])
                )
                raw_text = "\n".join(str(p.get("text") or "") for p in parts if p.get("text")).strip()
                if not raw_text:
                    last_err = f"{model_name}:EMPTY_CANDIDATE"
                    continue
                tag = "OK" if model_name == GEMINI_PRIMARY_MODEL else f"OK({model_name})"
                return raw_text, tag

            last_err = f"{model_name}:HTTP_{resp.status_code}:{resp.text[:100]}"
            if resp.status_code in (429, 503, 500) and wait_after > 0:
                await asyncio.sleep(wait_after)
                continue
            return None, last_err
        except Exception as exc:
            last_err = f"{model_name}:EXC:{type(exc).__name__}:{str(exc)[:70]}"
            if wait_after > 0:
                await asyncio.sleep(wait_after)
                continue
            return None, last_err

    return None, last_err


async def _refresh_ai_team_strength_estimates(
    client: httpx.AsyncClient,
    built_elo: Dict[str, Any],
    team_rows: List[Dict[str, Any]],
    competition_rows: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Load persistent AI priors and estimate only new teams in upcoming fixtures.

    Runs only when the global Elo cache is rebuilt (cold start/nightly), never
    in the synchronous per-match prediction path. Gemini is called at most once
    per refresh, with a small bounded batch; cached estimates are reused.
    """
    if not SUPABASE_URL.startswith("http"):
        return {}
    table_url = f"{SUPABASE_URL}/rest/v1/dfis_ai_team_strength_estimates"
    now = datetime.now(timezone.utc)
    cached: Dict[str, Dict[str, Any]] = {}
    try:
        cached_resp = await client.get(
            table_url,
            params={"select":"team_key,team_name,elo_rating,confidence,source,model,evidence,as_of,expires_at",
                    "expires_at":f"gt.{now.isoformat()}","limit":"1500"},
            headers=supa_headers(),
        )
        if cached_resp.status_code == 200:
            for row in cached_resp.json():
                key = normalize_team_key(row.get("team_name") or row.get("team_key"))
                if key:
                    cached[key] = row
    except Exception as exc:
        print("DFIS_AI_ELO_CACHE_READ_FAILED", type(exc).__name__, flush=True)

    team_by_id = {str(r.get("team_id")): str(r.get("canonical_name") or "").strip()
                  for r in team_rows if r.get("team_id") and r.get("canonical_name")}
    comp_by_id = {str(r.get("competition_id")): str(r.get("canonical_name") or "").strip()
                  for r in competition_rows if r.get("competition_id")}
    try:
        fixture_resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/matches",
            params={"select":"kickoff_at,home_team_id,away_team_id,competition_id,status",
                    "kickoff_at":f"gte.{now.isoformat()}",
                    "status":"in.(scheduled,not_started,NS)",
                    "order":"kickoff_at.asc","limit":"160"},
            headers=supa_headers(),
        )
        fixtures = fixture_resp.json() if fixture_resp.status_code == 200 else []
    except Exception as exc:
        fixtures = []
        print("DFIS_AI_ELO_FIXTURE_READ_FAILED", type(exc).__name__, flush=True)

    upcoming: Dict[str, str] = {}
    elo_teams = built_elo.get("teams") or {}
    for fixture in fixtures if isinstance(fixtures, list) else []:
        comp = comp_by_id.get(str(fixture.get("competition_id")), "")
        for side in ("home", "away"):
            name = team_by_id.get(str(fixture.get(f"{side}_team_id")), "")
            if not name:
                continue
            key = normalize_team_key(name)
            existing = elo_teams.get(key) or {}
            if int(existing.get("matches") or 0) > 0 or key in cached:
                continue
            upcoming.setdefault(name, comp)
    # Only one bounded Gemini call per global-Elo refresh; no fan-out per match.
    candidates = list(upcoming.items())[:10]
    if candidates and GEMINI_API_KEY:
        prompt = (
            "Estimate independent current club football strength for the teams below. "
            "Return ONLY valid JSON array: [{team_name,elo_rating,confidence,evidence}]. "
            "Use one consistent global club-Elo-like scale centered at 1500; stronger "
            "clubs higher, weaker lower. Consider current competitive level, known "
            "club stature and league. Do not infer strength from home/away or opponent. "
            "If evidence is weak, keep rating near 1500 and confidence <=0.20. "
            "Confidence must be 0.05-0.55 because this is an initial AI prior, not verified "
            "match history. Elo rating must be 1050-1950. Do not invent recent results. "
            "Evidence must be a short uncertainty-aware explanation. Teams: "
            + json.dumps([{"team_name":n,"competition":c} for n,c in candidates], ensure_ascii=False)
        )
        try:
            raw, tag = await _call_gemini_once(client, prompt, False, 12.0)
            if raw:
                cleaned = raw.strip()
                if cleaned.startswith("```"):
                    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
                    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
                parsed = json.loads(cleaned)
                if isinstance(parsed, dict):
                    parsed = parsed.get("teams") or parsed.get("estimates") or []
                allowed = {normalize_team_key(n): c for n,c in candidates}
                upserts = []
                for item in parsed if isinstance(parsed, list) else []:
                    if not isinstance(item, dict):
                        continue
                    name = str(item.get("team_name") or "").strip()
                    key = normalize_team_key(name)
                    if key not in allowed:
                        continue
                    try:
                        rating = max(1050.0, min(1950.0, float(item.get("elo_rating"))))
                        confidence = max(0.05, min(0.55, float(item.get("confidence") or 0.15)))
                    except (TypeError, ValueError):
                        continue
                    row = {
                        "team_key": key, "team_name": name,
                        "competition": allowed[key], "elo_rating": round(rating, 1),
                        "confidence": round(confidence, 3), "source": "gemini_ai_estimate",
                        "model": GEMINI_PRIMARY_MODEL,
                        "evidence": {"summary": str(item.get("evidence") or "")[:500], "response_tag":tag},
                        "as_of": now.isoformat(),
                        "updated_at": now.isoformat(),
                        "expires_at": (now + timedelta(days=30)).isoformat(),
                    }
                    upserts.append(row)
                    cached[key] = row
                if upserts:
                    write_resp = await client.post(
                        table_url, params={"on_conflict":"team_key"},
                        headers={**supa_headers(), "Prefer":"resolution=merge-duplicates,return=minimal"},
                        json=upserts,
                    )
                    write_resp.raise_for_status()
                    print("DFIS_AI_ELO_ESTIMATES_SAVED", {
                        "count":len(upserts), "teams":[r["team_name"] for r in upserts],
                        "model":GEMINI_PRIMARY_MODEL, "response_tag":tag,
                    }, flush=True)
            else:
                print("DFIS_AI_ELO_ESTIMATES_SKIPPED", tag, flush=True)
        except Exception as exc:
            print("DFIS_AI_ELO_ESTIMATES_FAILED", type(exc).__name__, str(exc)[:180], flush=True)

    output: Dict[str, Dict[str, Any]] = {}
    for row in cached.values():
        key = normalize_team_key(row.get("team_name") or row.get("team_key"))
        if key:
            output[key] = row
            # Also register the legal-suffix-free key used by global_elo resolver.
            core = re.sub(r"^(?:fc|cf|sc|afc)\s+", "", key)
            core = re.sub(r"\s+(?:fc|cf|sc|afc|club)$", "", core)
            output[core] = row
    return output


def _extract_prior_stage_digest(match_snaps: List[dict]) -> str:
    if not match_snaps:
        return "暂无历史阶段判断记录"

    digests: List[str] = []
    seen_modes = set()
    for s in match_snaps:
        meta = (s.get("top_scores") or {}).get("_dfis_meta") or {}
        if meta.get("is_manual_force") and len(match_snaps) > 2:
            continue
        m_tag = str(meta.get("narrative_mode") or s.get("stage_label") or "")
        short_s = str(meta.get("ai_short_summary") or "").strip()
        long_s = str(meta.get("ai_analysis") or "").strip()
        ph = float(s.get("prob_home") or 0) * 100
        pd = float(s.get("prob_draw") or 0) * 100
        pa = float(s.get("prob_away") or 0) * 100

        if m_tag in ("PREMATCH_INITIAL", "PREMATCH_INTEL", "PREMATCH_6H", "LINEUP", "HALFTIME"):
            if m_tag in seen_modes and m_tag != "LINEUP":
                continue
            seen_modes.add(m_tag)
            snippet = re.sub(r"\s+", " ", long_s)[:180]
            digests.append(
                f"- [{s.get('stage_label')}]（主{ph:.1f}%/平{pd:.1f}%/客{pa:.1f}%）：{short_s} | 要点：{snippet}..."
            )

    return "\n".join(digests[-4:]) if digests else "暂无历史阶段判断记录"


def _prematch_report_contains_live_timeline(text: str) -> bool:
    """Reject live-match narration in reports generated before kickoff."""
    content = re.sub(r"\s+", "", str(text or ""))
    forbidden_patterns = (
        r"哨响",
        r"开场哨",
        r"主裁判.{0,12}(吹响|鸣响|宣布)开场",
        r"比赛(已经|正式)?开始",
        r"比赛正在进行",
        r"双方正在(试探|攻防|交锋|展开)",
        r"场上(比分|局势|形势)",
        r"上半场",
        r"下半场",
        r"比赛来到第?\d+分钟",
        r"第\d+分钟",
        r"易边再战",
        r"终场哨",
        r"全场比赛结束",
    )
    return any(re.search(pattern, content) for pattern in forbidden_patterns)


def _format_time_to_kickoff_hint(match_date_str: str) -> str:
    ko_dt = _parse_iso_utc(match_date_str)
    diff_secs = (ko_dt - datetime.now(timezone.utc)).total_seconds()
    if diff_secs <= 0:
        return "比赛即将开球"
    total_hours = int(diff_secs // 3600)
    if total_hours >= 48:
        days = total_hours // 24
        rem_h = total_hours % 24
        return f"距离开赛约还有 {days} 天 {rem_h} 小时"
    if total_hours >= 1:
        return f"距离开赛约还有 {total_hours} 小时"
    mins = max(1, int(diff_secs // 60))
    return f"距离开赛仅剩约 {mins} 分钟"


async def generate_narrative_analysis_with_ai(
    client: httpx.AsyncClient,
    mode: str,
    league_cn: str,
    home_team: str,
    away_team: str,
    match_date_str: str,
    stage_label: str,
    clock_label: str,
    home_score: int,
    away_score: int,
    box_stats: Dict[str, Any],
    all_events: List[Dict[str, Any]],
    new_events: List[Dict[str, Any]],
    prev_snap: Optional[Dict[str, Any]],
    all_match_snaps: List[Dict[str, Any]],
    curr_probs: Tuple[float, float, float],
    home_rot: Optional[Dict[str, Any]] = None,
    away_rot: Optional[Dict[str, Any]] = None,
    cur_mods: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    home_form: Optional[Dict[str, Any]] = None,
    away_form: Optional[Dict[str, Any]] = None,
    state_h: Optional[MatchStateVector] = None,
    state_a: Optional[MatchStateVector] = None,
) -> Tuple[str, str, str, Dict[str, float], str]:
    # PREMATCH_CYCLE is a scheduler-level label; narrative generation reuses the
    # dedicated pre-match intelligence workflow, never the generic live fallback.
    if mode == "PREMATCH_CYCLE":
        mode = "PREMATCH_INTEL"

    p_h, p_d, p_a = curr_probs
    new_subs = [e for e in new_events if e["type"] == "sub"]
    cur_h_mod, cur_a_mod, cur_tot_mod = cur_mods
    prior_digest = _extract_prior_stage_digest(all_match_snaps)

    if prev_snap:
        prev_h = float(prev_snap.get("prob_home") or 0)
        prev_d = float(prev_snap.get("prob_draw") or 0)
        prev_a = float(prev_snap.get("prob_away") or 0)
        dh, dd, da = (p_h - prev_h) * 100, (p_d - prev_d) * 100, (p_a - prev_a) * 100
        prob_context = (
            f"上一阶段判断：{home_team}赢面 {prev_h*100:.1f}%，打平 {prev_d*100:.1f}%，{away_team}赢面 {prev_a*100:.1f}%\n"
            f"本阶段最新格局：{home_team}赢面 {p_h*100:.1f}%（变化 {dh:+.1f}%），打平 {p_d*100:.1f}%（变化 {dd:+.1f}%），{away_team}赢面 {p_a*100:.1f}%（变化 {da:+.1f}%）"
        )
    else:
        dh = dd = da = 0.0
        prob_context = f"当前胜算底盘参考：{home_team}赢面 {p_h*100:.1f}%，打平 {p_d*100:.1f}%，{away_team}赢面 {p_a*100:.1f}%"

    h_tags = "、".join((state_h.tags if state_h else []) or ["暂无足够场面数据判断"])
    a_tags = "、".join((state_a.tags if state_a else []) or ["暂无足够场面数据判断"])

    def build_fallback(reason_tag: str) -> Tuple[str, str, str, Dict[str, float], str]:
        sub_note = "；".join(s.get("text_cn", "") for s in new_subs) if new_subs else ""
        sot_h, sot_a = box_stats.get("sot_h"), box_stats.get("sot_a")
        poss_h, poss_a = box_stats.get("poss_h"), box_stats.get("poss_a")
        poss_text = f"{poss_h}%-{poss_a}%" if poss_h is not None and poss_a is not None else "暂无可靠控球数据"
        sot_text = f"{sot_h}-{sot_a}" if sot_h is not None and sot_a is not None else "暂无可靠射正数据"
        inj_list = box_stats.get("espn_injuries") or []
        inj_note = f"官方伤停名单显示：{'；'.join(inj_list[:6])}。" if inj_list else "目前官方接口暂未列出新增伤停名单。"
        h_last = (home_form or {}).get("last_match_str") or "暂无"
        a_last = (away_form or {}).get("last_match_str") or "暂无"
        time_hint = _format_time_to_kickoff_hint(match_date_str)
        fallback_mods: Dict[str, float] = {}

        if mode == "LINEUP":
            hs_str = "、".join(box_stats.get("home_starters") or []) or "官方暂未放出完整首发名单"
            as_str = "、".join(box_stats.get("away_starters") or []) or "官方暂未放出完整首发名单"
            txt = (
                f"【首发名单与排兵解读】{home_team}首发：{hs_str}；{away_team}首发：{as_str}。\n"
                f"{inj_note}基于实际出炉的首发配置，{home_team}赢面 {p_h*100:.1f}%，平局 {p_d*100:.1f}%，{away_team}赢面 {p_a*100:.1f}%。"
            )
            return txt, f"首发拆解：{home_team} {p_h*100:.1f}% vs {away_team} {p_a*100:.1f}%", sub_note, fallback_mods, f"FALLBACK:{reason_tag}"

        if mode == "PREMATCH_6H":
            txt = (
                f"【赛前6小时最新动态】{time_hint}，重点核查临场伤停与大名单变化：{inj_note}\n"
                f"结合近6小时情报对初盘进行微调后，目前{home_team}赢面 {p_h*100:.1f}%（{dh:+.1f}%），平局 {p_d*100:.1f}%，{away_team}赢面 {p_a*100:.1f}%（{da:+.1f}%）。"
            )
            return txt, f"6小时情报更新：主 {p_h*100:.1f}% ({dh:+.1f}%)", sub_note, {}, f"FALLBACK:{reason_tag}"

        if mode == "PREMATCH_INTEL":
            txt = (
                f"【赛前情报与伤停校准】{time_hint}，持续跟踪两队伤病与备战进展：{inj_note}\n"
                f"结合最新伤停线索评估后，目前{home_team}赢面 {p_h*100:.1f}%（{dh:+.1f}%），平局 {p_d*100:.1f}%，{away_team}赢面 {p_a*100:.1f}%（{da:+.1f}%）。"
            )
            return txt, f"赛前情报校准：主 {p_h*100:.1f}% ({dh:+.1f}%)", sub_note, {}, f"FALLBACK:{reason_tag}"

        if mode == "HALFTIME":
            txt = (
                f"【上半场复盘】半场比分 {home_team} {home_score}-{away_score} {away_team}，控球 {poss_text}，射正 {sot_text}。场上特征：{home_team}呈现[{h_tags}]，{away_team}呈现[{a_tags}]。\n\n"
                f"【下半场走势预测】易边再战后，目前{home_team}赢面 {p_h*100:.1f}%，打平可能 {p_d*100:.1f}%，{away_team}赢面 {p_a*100:.1f}%。"
            )
            return txt, f"半场 {home_score}-{away_score}：主 {p_h*100:.1f}% / 平 {p_d*100:.1f}%", sub_note, {}, f"FALLBACK:{reason_tag}"

        if mode == "FULLTIME":
            ev_list = "；".join(e["text_cn"] for e in all_events) if all_events else "双方鏖战 90 分钟"
            txt = (
                f"【战术成功点】终场比分 {home_team} {home_score}-{away_score} {away_team}，全场控球 {poss_text}，射正 {sot_text}。\n\n"
                f"【战术失败点】关键事件：{ev_list}。\n\n"
                f"【后续赛程展望】结合本场表现与双方状态，关注后续赛程体能与阵容轮换调整。"
            )
            return txt, f"终场复盘 {home_score}-{away_score}", sub_note, {}, f"FALLBACK:{reason_tag}"

        if mode == "PREMATCH_INITIAL":
            txt = (
                f"【首次赛前全景前瞻】{home_team}上一场：{h_last}；{away_team}上一场：{a_last}。{inj_note}"
                f"综合两队近期攻防走势与主客场底盘，目前判断{home_team}赢面 {p_h*100:.1f}%，平局 {p_d*100:.1f}%，{away_team}赢面 {p_a*100:.1f}%。"
            )
            return txt, f"初盘前瞻：主 {p_h*100:.1f}% / 客 {p_a*100:.1f}%", sub_note, {}, f"FALLBACK:{reason_tag}"

        ev_desc = "；".join(e["text_cn"] for e in new_events) if new_events else f"比赛来到 {clock_label}"
        txt = (
            f"{ev_desc}。场上控球 {poss_text}，射正 {sot_text}（{home_team}：{h_tags}；{away_team}：{a_tags}），"
            f"{home_team}赢面 {p_h*100:.1f}%（{dh:+.1f}%），平局 {p_d*100:.1f}%（{dd:+.1f}%），{away_team}赢面 {p_a*100:.1f}%（{da:+.1f}%）。"
        )
        return txt, f"{clock_label}：主 {dh:+.1f}% · 平 {dd:+.1f}% · 客 {da:+.1f}%", sub_note, {}, f"FALLBACK:{reason_tag}"

    if not GEMINI_API_KEY:
        return build_fallback("NO_GEMINI_KEY")

    prematch_timeline_rule = ""
    if mode in ("PREMATCH_INITIAL", "PREMATCH_INTEL", "PREMATCH_6H", "LINEUP"):
        prematch_timeline_rule = (
            "【最高优先级：严格锁定赛前时间线】当前报告生成阶段为赛前/首发阶段，比赛尚未开球。"
            "严禁写成直播、现场报道或赛中复盘；严禁声称主裁判已吹响开场哨、比赛已经开始、"
            "双方正在场上试探/攻防、当前场上比分、上半场/下半场、比赛分钟、终场等任何已发生的赛事情节。"
            "不得把赛前的预计战术写成已经发生的场面。只能使用已提供的历史比赛、伤停、训练、"
            "新闻和首发资料；谈及本场只能使用将来时或条件式，例如‘预计开场后’、‘若采取高位压迫’。"
            "如果没有可靠的赛前信息，就明确说明资料有限，不得补写现场剧情。\\n"
        )

    common_ban_rule = (
        "【铁律1：绝对说人话】在 ===LONG===、===SHORT===、===SUB=== 的正文里，严禁出现任何数学或统计建模术语（绝对不准出现“泊松”、“负二项”、“λ”、“lambda”、“期望进球”、“预期进球值”、“proxy_xg”、“Dixon-Coles”、“危险率”、“参数”、“乘数”、“收敛”、“方差”、“概率分布”、“SPD”等词），把概率升降与场面优劣用日常资深球迷聊球的口吻自然展开。\n"
        "【铁律2：严禁张冠李戴】只能依据下方提供的数据与线索分析，绝对不准把新闻里提到的对手主帅或转会传闻球员安到本队头上！若某条新闻与本队无关，直接忽略。\n"
        "【铁律3：战绩以官方档案为准】所有历史比赛的胜负与比分必须100%以官方记录为准，严禁采信英文新闻标题里的主客场数字顺序。"
    )
    if prematch_timeline_rule:
        common_ban_rule = prematch_timeline_rule + common_ban_rule

    mod_calibration_rule = (
        "【===MOD=== 战力量化刻度标准（必须严格执行）】\n"
        "- 数值只允许表达已核实、且尚未被官方首发/本地阵容模型计入的增量信息；没有明确证据时必须输出 1.00。\n"
        "- 1.00：没有确认的新增关键阵容信息；普通传闻、主观战意、必须取胜、媒体预测不得改数值。\n"
        "- 0.98 ~ 0.99：仅在确认一名常规主力缺阵、且该信息未进入现有首发/阵容计算时使用。\n"
        "- 0.96 ~ 0.98：仅在确认核心球员伤停/停赛，且本地首发数据尚未反映时使用；不得按球员名气猜测。\n"
        "- 1.01 ~ 1.04：仅在确认核心球员复出且本地首发数据尚未反映时使用。\n"
        "- total_goals_mod 仅允许 0.98 ~ 1.02；除非有明确、可核实的比赛环境信息，否则必须为 1.00。\n"
        "- 球员伤停/停赛的数值影响由 DFIS 数值引擎单独负责；===MOD=== 绝不可重复反映任何伤停/停赛影响，只能在 LONG/SHORT 中客观描述。\n"
        "- 绝不把轮换人数、杯赛身份、主场优势、球队排名或比赛重要性重复换算成战力系数。"
    )

    if box_stats.get("injury_records_present") or box_stats.get("injury_adjustment_applied"):
        mod_calibration_rule += (
            "\\n- 本场已由 DFIS 球员级伤停模型将确认伤停折算进 λ；"
            "===MOD=== 不得再次因同一伤停调整 home_mod、away_mod 或 total_goals_mod，"
            "这些数值若仅由伤停驱动必须输出 1.00。"
        )

    events_timeline_str = "\n".join(f"- {e['text_cn']}" for e in all_events) if all_events else "暂无关键事件记录"
    new_events_str = "\n".join(f"- {e['text_cn']}" for e in new_events) if new_events else "本轮没有尚未播报的新关键事件"
    stats_str = (
        f"控球率 {box_stats.get('poss_h')}% - {box_stats.get('poss_a')}%，"
        f"射门 {box_stats.get('shots_h')} - {box_stats.get('shots_a')}，"
        f"射正 {box_stats.get('sot_h')} - {box_stats.get('sot_a')}，"
        f"角球 {box_stats.get('corners_h')} - {box_stats.get('corners_a')}，"
        f"门将扑救 {box_stats.get('saves_h')} - {box_stats.get('saves_a')}，"
        f"黄牌 {box_stats.get('yellow_h')} - {box_stats.get('yellow_a')}，"
        f"红牌 {box_stats.get('red_h')} - {box_stats.get('red_a')}"
    )

    h_rot_summary = (home_rot or {}).get("summary_text") or "暂无上一场首发记录"
    a_rot_summary = (away_rot or {}).get("summary_text") or "暂无上一场首发记录"

    h_recent_lines = "\n".join(f"  * {x}" for x in ((home_form or {}).get("recent_lines") or [])) or "  * 暂无近5场记录"
    a_recent_lines = "\n".join(f"  * {x}" for x in ((away_form or {}).get("recent_lines") or [])) or "  * 暂无近5场记录"

    state_context_str = (
        f"- {home_team} 场上态势：{h_tags}（防守承压={state_h.d_pressure if state_h else 0:+.2f}，反击威胁={state_h.c_counter if state_h else 0:.2f}）\n"
        f"- {away_team} 场上态势：{a_tags}（防守承压={state_a.d_pressure if state_a else 0:+.2f}，反击威胁={state_a.c_counter if state_a else 0:.2f}）"
    )

    if mode == "PREMATCH_INITIAL":
        inj_str = "；".join(box_stats.get("espn_injuries") or []) or "暂无"
        h_news_str, a_news_str = await fetch_free_prematch_news(
            client=client, home_team=home_team, away_team=away_team,
            league_slug=box_stats.get("league_slug", ""), window_token="3d",
        )
        prompt = f"""你是一位资深足球跟队记者与战术评论员。这是 {league_cn} 比赛 {home_team}（主） vs {away_team}（客）（开赛时间：{match_date_str}）的【首次完整赛前前瞻】。
你需要建立完整的初盘基本面档案，并给出量化战力修正！
{common_ban_rule}
{mod_calibration_rule}

【两队近期5场真实战果档案】
- {home_team}（主队）最近5场真实赛果：
{h_recent_lines}
- {away_team}（客队）最近5场真实赛果：
{a_recent_lines}

【近3日新闻与伤停线索】
- {home_team} 动态：
{h_news_str}
- {away_team} 动态：
{a_news_str}
- 官方伤病记录：{inj_str}
- {home_team} 上一场首发参考：{h_rot_summary}
- {away_team} 上一场首发参考：{a_rot_summary}
- {prob_context}

请按以下格式输出一篇 **650~850 字** 的【首次完整赛前前瞻】：
===LONG===
【近况与基本面盘点】完整梳理两队近5场的胜负走向、进失球效率、主客场表现与体能间隔。
【伤停隐患与阵容预测】结合官方伤停与近期新闻，分析两队人员齐整度与潜在轮换风险。
【战术对位与初盘胜负手】剖析两队打法克制关系，给出初盘阶段的胜算倾向与比赛节奏预判。
===SHORT===
写一句28字以内的初盘核心看点
===SUB===
===MOD===
{{"home_mod": 1.0, "away_mod": 1.0, "total_goals_mod": 1.0}}
"""

    elif mode == "PREMATCH_INTEL":
        inj_str = "；".join(box_stats.get("espn_injuries") or []) or "暂无新增官方伤停"
        h_news_str, a_news_str = await fetch_free_prematch_news(
            client=client, home_team=home_team, away_team=away_team,
            league_slug=box_stats.get("league_slug", ""), window_token="2d",
        )
        time_hint = _format_time_to_kickoff_hint(match_date_str)
        prompt = f"""你是一位跟进 {league_cn} 焦点战 {home_team}（主） vs {away_team}（客）（开赛时间：{match_date_str}）的跟队记者。
{time_hint}！此前初盘已经建立过两队近5场战绩和基本面档案，**这次严禁编造“不足6小时”之类的错误时间表述，也不要重复罗列历史比分套话，重点核查最新伤停动态、训练备战消息与盘面微调**！
{common_ban_rule}
{mod_calibration_rule}

【此前初盘判断摘要（供衔接参考）】
{prior_digest}

【最新伤停与动态核查】
- 官方最新伤停名单：{inj_str}
- {home_team} 最新动态：
{h_news_str}
- {away_team} 最新动态：
{a_news_str}
- 当前战力系数：主队={cur_h_mod}，客队={cur_a_mod}，总进球倾向={cur_tot_mod}
- {prob_context}

请严格按以下格式输出一篇 **380~520 字** 的【赛前情报与伤停校准】：
===LONG===
【最新伤停与备战动态】直接点明目前有哪些球员确认伤缺、存疑或恢复合练，以及两队赛前备战的最新风向（若无突发大新闻，客观说明双方备战平稳、按原计划推进）。
【战力与胜算微调】对比初盘判断，说明最新消息对哪一方的排兵布阵影响最大，以及胜算倾向是否发生偏移。
===SHORT===
写一句28字以内的赛前情报校准摘要
===SUB===
===MOD===
{{"home_mod": {cur_h_mod}, "away_mod": {cur_a_mod}, "total_goals_mod": {cur_tot_mod}}}
"""

    elif mode == "PREMATCH_6H":
        inj_str = "；".join(box_stats.get("espn_injuries") or []) or "暂无新增官方伤停"
        h_news_str, a_news_str = await fetch_free_prematch_news(
            client=client, home_team=home_team, away_team=away_team,
            league_slug=box_stats.get("league_slug", ""), window_token="1d",
        )
        time_hint = _format_time_to_kickoff_hint(match_date_str)
        prompt = f"""你是一位跟进 {league_cn} 焦点战 {home_team}（主） vs {away_team}（客）（开赛时间：{match_date_str}）的现场记者。
{time_hint}，已进入赛前最后 6 小时冲刺窗口！我们在初盘已经完整分析过两队近5场战绩和基本面了，**这次严禁重复罗列近5场历史比分和基础套话，只聚焦赛前6小时内的最新增量情报与盘面微调**！
{common_ban_rule}
{mod_calibration_rule}

【此前初盘判断摘要（不要重复照抄）】
{prior_digest}

【赛前6小时最新情报与伤停核查】
- 官方最新伤停名单：{inj_str}
- {home_team} 临近赛前新消息：
{h_news_str}
- {away_team} 临近赛前新消息：
{a_news_str}
- 当前战力系数：主队={cur_h_mod}，客队={cur_a_mod}，总进球倾向={cur_tot_mod}
- {prob_context}

请严格按以下格式输出一篇 **380~520 字** 的【赛前6小时增量情报简报】：
===LONG===
【近6小时突发情报与伤停确认】直接点明临近赛前有哪些球员确认无缘大名单、带伤出战或火线复出，以及赛前发布会/训练透露的最新信号（若无突发大新闻，客观说明双方备战平稳、按原计划推进）。
【临场战力与胜算微调】对比初盘判断，说明这波赛前6小时消息对哪一方的排兵布阵影响最大，以及胜算倾向是否发生偏移。
===SHORT===
写一句28字以内的6小时增量情报摘要
===SUB===
===MOD===
{{"home_mod": {cur_h_mod}, "away_mod": {cur_a_mod}, "total_goals_mod": {cur_tot_mod}}}
"""

    elif mode == "LINEUP":
        h_start = "、".join(box_stats.get("home_starters") or []) or "未获取"
        a_start = "、".join(box_stats.get("away_starters") or []) or "未获取"
        h_bench = "、".join(box_stats.get("home_bench") or []) or "未获取"
        a_bench = "、".join(box_stats.get("away_bench") or []) or "未获取"
        inj_str = "；".join(box_stats.get("espn_injuries") or []) or "无"

        prompt = f"""你是 DFIS 的资深足球战术分析师。{league_cn} {home_team}（主） vs {away_team}（客）的官方首发与替补名单刚刚公布。请在此前完整赛前基本面分析的基础上，完成最终版赛前前瞻。
**分析原则：首发名单是本阶段最重要的新增信息，但不是唯一分析内容。必须把双方近期状态、赛季表现/主客场特点、此前战术判断与最新首发结合起来；不能因为首发公布就丢掉近况分析，也不能把此前报告整段重复一遍。**
{common_ban_rule}
{mod_calibration_rule}

【此前赛前判断与情报脉络】
{prior_digest}

【双方近期真实赛果（用于判断状态趋势，不要机械复述比分）】
- {home_team} 最近5场：
{h_recent_lines}
- {away_team} 最近5场：
{a_recent_lines}

【官方首发与替补名单（本阶段核心新增依据）】
- {home_team} 正式首发11人：{h_start}
- {home_team} 与上一场首发对比：{h_rot_summary}
- {home_team} 替补席：{h_bench}
- {away_team} 正式首发11人：{a_start}
- {away_team} 与上一场首发对比：{a_rot_summary}
- {away_team} 替补席：{a_bench}
- 已知伤停：{inj_str}
- 当前 DFIS 战力修正：主队={cur_h_mod}，客队={cur_a_mod}，总进球倾向={cur_tot_mod}
- 当前 DFIS 胜平负及相关预测：{prob_context}

【事实与推断边界——必须遵守】
1. 近期状态要分析趋势和含义，例如连续性、攻防稳定性、主客场差异、赛程间隔；只有输入中有对应数据时才能给出具体数字，不得自行补造进球、射门、控球率或排名。
2. 只有在输入明确提供阵型/球员位置，或可靠资料足以确认时，才能写具体阵型与位置职责。当前若只有球员姓名，不能仅凭姓名猜阵型、左右边路、球员角色或直接对位；应坦白说明官方名单未提供足够位置资料。
3. 轮换分析必须以本场首发与上一场首发对比为依据。不能把未出现在首发中的球员直接说成受伤、轮休或被弃用，除非伤停/名单资料明确支持。
4. 替补席分析不能只凭姓名封为“王牌”。只有具备可靠球员资料、位置和近期表现依据时，才评价其进攻、防守或改变比赛的能力；否则客观说明替补资料有限。
5. 战术风格与克制关系必须有此前报告、近期比赛资料或明确情报支撑。区分“已知事实”“合理推断”和“赛前设想”，不得把预测写成已经发生的比赛场面。
6. 本阶段是在原有判断上更新：指出首发公布后哪些判断得到支持、哪些需要修正、哪些仍无法确认。不要无依据地大幅改变胜负倾向。
7. 胜平负概率只引用 DFIS 提供的数值，不得自行计算、改写或声称 AI 独立调整了概率。战力修正字段只能遵守上方校准规则；没有未被现有模型计入的可靠新增信息时，三个修正值保持 1.00。

请严格按以下格式输出一篇 **700~900 字** 的【官方首发与赛前综合战术前瞻】：
===LONG===
【一、近期状态与基本面对照】结合双方近5场真实表现及此前基本面判断，分析状态趋势、攻防稳定性和主客场因素，解释这些因素对本场的意义；避免逐场照抄比分。
【二、正式首发与人员变化】分析首发完整度、核心球员是否出场、与上一场相比的实际变化及其可能影响。阵型和位置只有在资料可靠时才具体判断。
【三、战术对位与比赛关键点】结合有依据的球队打法、人员配置和近期表现，分析可能的攻防重点、优势区域及潜在风险；资料不足的对位不要编造。
【四、替补深度与临场调整】根据可靠球员资料评估双方替补可提供的进攻、防守或体能调整；没有球员能力资料时明确保留，不要凭姓名猜测。
【五、最终比赛展望】综合近况、主客场、伤停、首发与替补，给出可能的比赛节奏、双方各自的取胜路径、关键变量，并准确引用当前 DFIS 胜平负预测。说明首发公布后相较此前判断的变化。
===SHORT===
写一句28字以内、同时体现近期状态与首发关键变化的核心看点。
===SUB===
===MOD===
{{"home_mod": {cur_h_mod}, "away_mod": {cur_a_mod}, "total_goals_mod": {cur_tot_mod}}}
"""

    elif mode == "HALFTIME":
        h_bench = "、".join(box_stats.get("home_bench") or []) or "未知"
        a_bench = "、".join(box_stats.get("away_bench") or []) or "未知"
        prompt = f"""你是一位顶级足球评论员。现在 {league_cn} 比赛 {home_team}（主） vs {away_team}（客） 进入【中场休息】，当前比分 {home_score}-{away_score}！
请紧扣上半场实际打出来的场面与首发兑现情况，撰写【中场复盘与下半场预测】。
{common_ban_rule}

【赛前与首发预期脉络】
{prior_digest}

【上半场实况全貌】
- 半场比分：{home_team} {home_score} - {away_score} {away_team}
- 上半场关键事件：
{events_timeline_str}
- 上半场技术统计：{stats_str}
{state_context_str}
- {home_team} 替补席可用后手：{h_bench}
- {away_team} 替补席可用后手：{a_bench}
- {prob_context}

请写一篇 **650~900 字** 的【中场深度分析】，严格按以下格式输出：
===LONG===
【上半场战局复盘：比分与场面是否匹配？】
结合控球、射正、关键事件与首发部署的实际效果，拆解前 45 分钟谁真正掌控了主动权、领先/落后方各自做对了什么或暴露了什么漏洞（区分真压制与偶然领先）。

【下半场前瞻与变招推演】
结合双方替补席具体可用球员，预测两队主帅在更衣室会做出什么针对性调整（如换上主力加强冲击、低位收缩防反或调整站位），以及下半场45分钟的走势与最终胜负走向。
===SHORT===
写一句28字以内的半场复盘与下半场看点
===SUB===
"""

    elif mode == "FULLTIME":
        prompt = f"""你是一位资深足球战术专栏作家。现在 {league_cn} 焦点战 {home_team} {home_score} - {away_score} {away_team} 已经【全场比赛结束】！
请结合赛前预期、首发部署与全场90分钟实际进程，按【战术成功点、战术失败点、后续展望】三个维度撰写深度赛后复盘。
{common_ban_rule}

【赛前与中场脉络回顾】
{prior_digest}

【全场完整档案】
- 终场比分：{home_team} {home_score} - {away_score} {away_team}
- 全场事件时间线：
{events_timeline_str}
- 全场技术统计：{stats_str}
{state_context_str}

请写一篇 **750~1000 字** 的【赛后战术复盘】，严格按以下格式输出：
===LONG===
【战术成功点：胜方/拿分方赢在哪里？】
结合进球方式、关键球员发挥、阵型克制与临场换人调整，复盘表现更好或成功拿分的一方究竟做对了哪几步关键决策（若双方战平，则分别点出各自见效的战术亮点）。

【战术失败点：败方/失分方输在哪里？】
直指失利或未能全取三分的一方在排兵布阵、防守盯人、中场失控、体能下滑或换人时机上的具体败笔与隐患。

【后续赛程展望】
总结这场赛果对两队接下来的积分排名走势、核心球员状态/伤停隐患以及下一轮比赛心态的深远影响。
===SHORT===
写一句28字以内的终场战术复盘标题
===SUB===
"""

    else:
        prompt = f"""你是 DFIS 的足球比赛数据解说员。你不是小说作者，不负责补剧情。
比赛：{league_cn}｜{home_team}（主）vs {away_team}（客）
当前官方比赛时间：{clock_label}
当前确认比分：{home_score}-{away_score}

{common_ban_rule}

【最高优先级：事实纪律】
1. 只能陈述下方明确提供的事件和统计。禁止虚构射门、扑救、压迫、反击、控场、球员状态、教练意图、观众反应或比赛走势。
2. 不得把控球率高直接等同于占据优势；不得把射正数、角球或单一统计直接解释成压制。缺少支撑的判断直接省略，不要解释为什么无法判断。
3. 当前比分和比赛时间以本提示开头为准。不得沿用旧比分、旧分钟或历史报告里的比赛状态。
4. 本轮事件列表只代表尚未播报的事件，不是完整历史。绝对禁止重复任何已经在此前战报/时间轴中播报过的事件；进球、黄牌、红牌、点球、换人均不得为了交代背景再次复述。历史事件只留在时间轴，不得带入本轮新战报。
5. 只播报本轮新增且尚未播报的事件。若事件分钟明显早于当前时间，必须按事件原始分钟如实说明是延迟补报，绝不能说成刚刚发生；不得张冠李戴。
6. 点球必须区分“获得点球”和“点球破门”。只有明确的判罚描述能确认手球或犯规时，才说明具体原因；若无法确认原因，只写“获得点球”，不要补充原因、解释信息来源或提及信息缺失。若同一轮同时有点球判罚和点球进球，合并叙述一次，交代已确认的判罚原因（如有）及随后罚进/罚失结果，不得拆成重复的两段剧情。
6. 概率变化只描述本次模型结果的变化方向和幅度，不代表场面事实。变化很小（绝对值小于1个百分点）时，必须称为“轻微波动”，不得写成局势逆转、优势易手或胜负悬念骤变。
7. 若事件与统计不足以支持战术结论，只做简短事实播报，不要为了凑字数分析战术。禁止使用“完全掌控”“彻底压制”“陷入崩盘”等夸张结论，除非数据有明确、持续且多项一致的证据。

【本次可用证据】
- 本轮尚未播报的新增事件（不是完整历史事件表；不得复述已播报事件）：
{new_events_str}
- 当前累计技术统计（不是本轮新增量）：
{stats_str}
- 模型场上态势标签（仅作辅助线索，不是已发生事实）：
{state_context_str}
- 本阶段胜算及相对上一阶段的变化：
{prob_context}

【写作任务】
只解释本轮真正值得关注的变化。先核对事件分钟与当前时间；再判断事件是否足以影响比赛；最后谨慎解释概率变化。
如果本轮只有黄牌：只说明谁在何时吃牌，不要重复旧黄牌，也不要擅自推断犯规原因或比赛走势。
如果本轮出现点球判罚：必须说明获得点球的一方；只有能明确确认手球或犯规时，才解释具体原因。无法确认原因时，只写获得点球，不补充原因，也不解释原因缺失。若同时存在点球进球事件，合并成一条完整事实，不得重复讲述。
如果本轮只有普通换人：只说明换人事实；无法确认球员特点或换人意图时，直接省略相关分析。
如果没有尚未播报的有效新增事件：不得重新讲述历史进球、黄牌、点球或换人；只围绕本阶段新变化的统计和概率变化简述。
正文控制在 **80~150个汉字**，最多两段，避免重复上一条战报。

严格按以下格式输出：
===LONG===
用简洁、克制的语言说明本轮已确认事实及其有限影响。任何无法确认的细节直接省略，不要猜测，也不要提及信息不足、数据缺失或无法判断。
===SHORT===
一句不超过20字的事实型摘要；没有明显变化时写“比赛数据暂无明显变化”。
===SUB===
{"仅当本轮确有换人且输入提供了上下场球员的可靠信息时，简述换人事实；没有资料或没有换人则留空。"}
"""

    raw_text, status_tag = await _call_gemini_once(
        client=client,
        prompt=prompt,
        use_search=False,
        timeout_sec=28.0,
    )

    if not raw_text:
        return build_fallback(status_tag)

    long_txt, short_txt, sub_txt, mods = parse_delimited_ai_output(raw_text)
    if not long_txt:
        return build_fallback(f"PARSE_EMPTY:{status_tag}")

    # Prompt instructions alone are not a guarantee. Enforce the timeline
    # boundary after generation so a pre-kickoff report cannot publish invented
    # live commentary even when the model ignores the prompt.
    if mode in ("PREMATCH_INITIAL", "PREMATCH_INTEL", "PREMATCH_6H", "LINEUP"):
        generated_text = "\\n".join((long_txt, short_txt, sub_txt))
        if _prematch_report_contains_live_timeline(generated_text):
            print("DFIS_AI_REPORT_TIMELINE_REJECTED", {
                "mode": mode,
                "stage_label": stage_label,
                "reason": "live_narrative_in_prematch_report",
            }, flush=True)
            return build_fallback("PREMATCH_TIMELINE_REJECTED")

    return long_txt, short_txt, sub_txt, mods, status_tag


async def evaluate_substitutions_mod_with_ai(
    client: httpx.AsyncClient,
    league_cn: str,
    home_team: str,
    away_team: str,
    clock_label: str,
    home_score: int,
    away_score: int,
    new_subs: List[Dict[str, Any]],
    prev_sub_mod_h: float,
    prev_sub_mod_a: float,
) -> Tuple[float, float]:
    if not new_subs:
        return prev_sub_mod_h, prev_sub_mod_a

    def fallback_mod() -> Tuple[float, float]:
        dh, da = 0.0, 0.0
        for s in new_subs:
            step = -0.025 if s.get("is_injury") else 0.015
            if s.get("side_key") == "HOME":
                dh += step
            elif s.get("side_key") == "AWAY":
                da += step
        return round(clamp(prev_sub_mod_h + dh, 0.80, 1.25), 3), round(clamp(prev_sub_mod_a + da, 0.80, 1.25), 3)

    if not GEMINI_API_KEY:
        return fallback_mod()

    sub_lines = "\n".join(f"- {s['text_cn']} (是否受伤={s.get('is_injury', False)})" for s in new_subs)
    prompt = f"""评估以下换人/伤退对两队剩余战力的微调乘数增量（范围 -0.10 到 +0.10）：
赛事：{league_cn} | {home_team} vs {away_team} | 时间：{clock_label} | 比分：{home_score}-{away_score}
事件：
{sub_lines}
仅返回 JSON：{{"delta_h": 0.0, "delta_a": 0.0}}"""

    try:
        resp = await client.post(
            f"{GEMINI_BASE}/{GEMINI_FALLBACK_MODEL}:generateContent?key={GEMINI_API_KEY}",
            timeout=10.0,
            headers={"Content-Type": "application/json"},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.15, "responseMimeType": "application/json"},
            },
        )
        if resp.status_code != 200:
            return fallback_mod()
        raw_text = resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "{}")
        parsed = json.loads(raw_text)
        dh = clamp(float(parsed.get("delta_h", 0.0)), -0.12, 0.12)
        da = clamp(float(parsed.get("delta_a", 0.0)), -0.12, 0.12)
        return round(clamp(prev_sub_mod_h + dh, 0.80, 1.25), 3), round(clamp(prev_sub_mod_a + da, 0.80, 1.25), 3)
    except Exception:
        return fallback_mod()


def get_snap_meta(snap: Optional[dict]) -> Dict[str, Any]:
    if not snap:
        return {}
    return (snap.get("top_scores") or {}).get("_dfis_meta") or {}


def get_auto_snapshots(snaps: List[dict]) -> List[dict]:
    return [s for s in snaps if not get_snap_meta(s).get("is_manual_force")]


def _get_prematch_snapshot(snaps: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Return the latest genuine automatic minute-zero prematch snapshot."""
    pre_snaps = [
        s for s in get_auto_snapshots(snaps)
        if int(s.get("minute") or 0) == 0
        and any(k in str(s.get("stage_label") or "") for k in ("赛前", "初盘", "首发", "6小时"))
    ]
    return pre_snaps[-1] if pre_snaps else None


def _get_prematch_expected_goals(
    match_row: Dict[str, Any],
    snaps: List[Dict[str, Any]],
) -> Optional[Tuple[float, float]]:
    """Return lambdas from the exact same latest prematch snapshot used by the archive probabilities."""
    base_snap = _get_prematch_snapshot(snaps)
    if not base_snap:
        return None
    meta = get_snap_meta(base_snap)
    try:
        lh = float(meta.get("lam_h") or 0)
        la = float(meta.get("lam_a") or 0)
    except (TypeError, ValueError):
        return None
    if lh > 0.1 and la > 0.1 and math.isfinite(lh) and math.isfinite(la):
        return lh, la
    return None


def _has_red_card_in_snaps(snaps: List[Dict[str, Any]]) -> bool:
    for s in snaps:
        meta = get_snap_meta(s)
        if int(meta.get("red_h") or 0) > 0 or int(meta.get("red_a") or 0) > 0:
            return True
        if any(isinstance(event, dict) and event.get("type") == "red_card"
               for event in (meta.get("new_events") or [])):
            return True
    return False

def _observed_event_minute(clock: Any) -> Optional[float]:
    """Parse only a minute actually supplied by the event feed."""
    match = re.search(r"(\d+)(?:\+(\d+))?", str(clock or ""))
    if not match:
        return None
    return float(clamp(int(match.group(1)) + int(match.group(2) or 0), 0, 110))


def _red_card_events_from_snaps(snaps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collect deduplicated, side-labelled red-card events with their observed clocks."""
    events: Dict[str, Dict[str, Any]] = {}
    for snap in snaps or []:
        meta = get_snap_meta(snap)
        for event in meta.get("new_events") or []:
            if not isinstance(event, dict) or event.get("type") != "red_card":
                continue
            side = str(event.get("side_key") or "").upper()
            if side not in ("HOME", "AWAY"):
                continue
            uid = str(event.get("uid") or f"{side}:{event.get('clock') or ''}")
            events[uid] = {
                "uid": uid, "side_key": side,
                "clock": str(event.get("clock") or ""),
                "minute": _observed_event_minute(event.get("clock")),
            }
    return sorted(events.values(), key=lambda item: (
        item.get("minute") if item.get("minute") is not None else 999.0,
        item["uid"],
    ))


def _continuous_learning_rate(n_samples: int, lr_max: float = 0.11, lr_min: float = 0.035, half_scale: float = 8.0) -> float:
    n = max(0, int(n_samples))
    return lr_min + (lr_max - lr_min) / (1.0 + n / max(1.0, half_scale))


def _weighted_process_evidence(parts: Dict[str, Optional[float]]) -> float:
    """Combine process evidence without counting shot accuracy twice.

    Shot accuracy is already represented by the dedicated proc_h/proc_a
    signal in compute_updated_ratings_pair. Keep it out of this composite
    while retaining shot volume and shots-on-target as distinct evidence.
    """
    weights = {
        "shot_volume": 0.08, "shots_on_target": 0.13,
        "possession": 0.06, "corners": 0.06,
        "proxy_xg": 0.35, "pass_accuracy": 0.05,
        "offsides": 0.03, "saves": 0.04,
        "fouls": 0.02, "yellow_cards": 0.01,
    }
    available_weight = sum(
        weights[key] for key, value in parts.items()
        if key in weights and value is not None
    )
    if available_weight <= 0.0:
        return 0.0
    return sum(
        float(value) * weights[key]
        for key, value in parts.items()
        if key in weights and value is not None
    ) / available_weight


def compute_updated_ratings_pair(
    home_team: str,
    away_team: str,
    league_cn: str,
    exp_h: float,
    exp_a: float,
    actual_h: int,
    actual_a: int,
    ratings_map: Dict[str, Dict[str, Any]],
    has_red_card: bool = False,
    process_features: Optional[Dict[str, Any]] = None,
    red_card_events: Optional[List[Dict[str, Any]]] = None,
    opponent_matchup_context: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    prof = get_comp_profile("", league_cn)
    comp_learn_weight = float(prof.get("learn_w") or 1.0)
    red_events = [e for e in (red_card_events or []) if isinstance(e, dict)]
    def red_learning_reliability(side: str) -> float:
        reliability = 1.0
        for event in red_events:
            event_side = str(event.get("side_key") or "").upper()
            minute = event.get("minute")
            if minute is None:
                minute = _observed_event_minute(event.get("clock"))
            # Never invent a sending-off minute. Unknown-time cards receive a
            # conservative, explicit reliability penalty on both sides.
            if minute is None:
                reliability *= 0.65
                continue
            exposure = clamp((90.0 - float(minute)) / 90.0, 0.0, 1.0)
            if event_side == side:
                reliability *= 1.0 - 0.40 * exposure
            elif event_side in ("HOME", "AWAY"):
                reliability *= 1.0 - 0.20 * exposure
        if has_red_card and not red_events:
            return 0.65
        return clamp(reliability, 0.45, 1.0)
    red_rel_h = red_learning_reliability("HOME")
    red_rel_a = red_learning_reliability("AWAY")

    h_rec = dict(ratings_map.get(home_team) or {
        "team_name": home_team,
        "league": league_cn,
        "attack_strength": 1.0,
        "defense_weakness": 1.0,
        "matches_learned": 0,
    })
    a_rec = dict(ratings_map.get(away_team) or {
        "team_name": away_team,
        "league": league_cn,
        "attack_strength": 1.0,
        "defense_weakness": 1.0,
        "matches_learned": 0,
    })

    h_n = int(h_rec.get("matches_learned") or 0)
    a_n = int(a_rec.get("matches_learned") or 0)

    # Side/time-aware evidence discount: an early dismissal reduces the
    # reliability of both teams' match evidence, with a larger discount for
    # the side playing short. Later dismissals have proportionally less effect.
    lr_h = _continuous_learning_rate(h_n) * comp_learn_weight * red_rel_h
    lr_a = _continuous_learning_rate(a_n) * comp_learn_weight * red_rel_a

    safe_exp_h = max(0.35, float(exp_h))
    safe_exp_a = max(0.35, float(exp_a))
    disp = max(0.05, float(prof.get("tail_disp") or 0.14))

    var_h = safe_exp_h + disp * (safe_exp_h ** 2)
    var_a = safe_exp_a + disp * (safe_exp_a ** 2)

    z_h = clamp((float(actual_h) - safe_exp_h) / math.sqrt(var_h), -2.5, 2.5)
    z_a = clamp((float(actual_a) - safe_exp_a) / math.sqrt(var_a), -2.5, 2.5)

    # Optional shot-process evidence from the final provider snapshot. It is
    # shrunk strongly for low shot counts and never substitutes for goal outcomes.
    pf = process_features or {}
    def process_signal(side: str) -> float:
        shots = pf.get(f"shots_{side}")
        sot = pf.get(f"sot_{side}")
        try:
            shots_f, sot_f = float(shots), float(sot)
        except (TypeError, ValueError):
            return 0.0
        if shots_f < 5 or shots_f <= 0:
            return 0.0
        accuracy = clamp(sot_f / shots_f, 0.0, 1.0)
        reliability = clamp(shots_f / (shots_f + 20.0), 0.0, 0.5)
        return clamp((accuracy - 0.30) / 0.20, -1.5, 1.5) * reliability

    proc_h = process_signal("h")
    proc_a = process_signal("a")
    momentum_h = clamp(float(pf.get("momentum_signal_h") or 0.0), -1.0, 1.0)
    momentum_a = clamp(float(pf.get("momentum_signal_a") or 0.0), -1.0, 1.0)
    # LFMS is a low-weight, outcome-checked process feature. It is not treated
    # as a goal or as permanent team strength by itself.
    lfms_h = clamp(float(pf.get("lead_fragility_signal_h") or 0.0), 0.0, 1.0)
    lfms_a = clamp(float(pf.get("lead_fragility_signal_a") or 0.0), 0.0, 1.0)
    # Multi-dimensional full-time evidence. Each component is reliability-shrunk;
    # proxy-xG is kept separate from shots because it is derived from live shot events.
    def bounded_signal(value: Any, centre: float, scale: float, reliability: float = 0.35) -> float:
        try:
            v = float(value)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(v):
            return 0.0
        return clamp((v - centre) / max(0.01, scale), -1.5, 1.5) * clamp(reliability, 0.0, 0.45)

    def side_process(side: str) -> Dict[str, Optional[float]]:
        def numeric(key: str) -> Optional[float]:
            try:
                value = pf.get(f"{key}_{side}")
                value = float(value) if value is not None else None
                return value if value is not None and math.isfinite(value) else None
            except (TypeError, ValueError):
                return None
        sh, so = numeric("shots"), numeric("sot")
        shot_rel = clamp(sh / (sh + 20.0), 0.0, 0.45) if sh is not None and sh >= 5 else 0.0
        accuracy = so / sh if sh is not None and sh > 0 and so is not None else None
        return {
            "shot_volume": bounded_signal(sh, 12.0, 7.0, shot_rel) if sh is not None else None,
            "shots_on_target": bounded_signal(so, 4.0, 3.0, shot_rel) if so is not None else None,
            "shot_accuracy": bounded_signal(accuracy, 0.30, 0.20, shot_rel) if accuracy is not None else None,
            "possession": bounded_signal(numeric("possession"), 50.0, 20.0, 0.20) if numeric("possession") is not None else None,
            "corners": bounded_signal(numeric("corners"), 5.0, 4.0, 0.18) if numeric("corners") is not None else None,
            "proxy_xg": bounded_signal(numeric("proxy_xg"), 1.25, 0.85, 0.30) if numeric("proxy_xg") is not None else None,
            "pass_accuracy": bounded_signal(numeric("pass_pct"), 82.0, 12.0, 0.12) if numeric("pass_pct") is not None else None,
            "offsides": bounded_signal(numeric("offsides"), 2.0, 2.0, 0.10) if numeric("offsides") is not None else None,
            "saves": bounded_signal(numeric("saves"), 3.0, 2.5, 0.10) if numeric("saves") is not None else None,
            "fouls": bounded_signal(numeric("fouls"), 12.0, 6.0, 0.08) if numeric("fouls") is not None else None,
            "yellow_cards": bounded_signal(numeric("yellow"), 1.5, 1.5, 0.06) if numeric("yellow") is not None else None,
        }

    hp, ap = side_process("h"), side_process("a")
    # Goal residuals are already opponent-conditioned through the exact
    # pre-match lambdas. Condition the auxiliary process evidence separately:
    # attacking evidence is judged against the opponent's defence, while
    # defensive evidence is judged against the opposing attack.
    opponent_context = build_opponent_strength_context(opponent_matchup_context or {})
    process_h = _weighted_process_evidence(hp)
    process_a = _weighted_process_evidence(ap)

    process_h_attack, factor_h_attack = condition_process_evidence(
        process_h, opponent_context["home_attack_challenge"]
    )
    process_a_attack, factor_a_attack = condition_process_evidence(
        process_a, opponent_context["away_attack_challenge"]
    )
    process_h_for_away_defence, factor_h_for_away_defence = condition_process_evidence(
        process_h, opponent_context["away_defence_challenge"]
    )
    process_a_for_home_defence, factor_a_for_home_defence = condition_process_evidence(
        process_a, opponent_context["home_defence_challenge"]
    )
    # Shot accuracy is independent of the composite above, so apply the same
    # opponent context to it without counting it twice.
    proc_h_attack, _ = condition_process_evidence(
        proc_h, opponent_context["home_attack_challenge"]
    )
    proc_a_attack, _ = condition_process_evidence(
        proc_a, opponent_context["away_attack_challenge"]
    )
    # Positive output against a strong opponent is more informative; failure
    # against a weak opponent is more concerning. The bounded directional
    # adjustment prevents one fixture from dominating long-run ratings.
    z_h_attack = clamp(0.78 * z_h + 0.14 * process_h_attack + 0.04 * proc_h_attack + 0.03 * momentum_h + 0.01 * lfms_h, -2.5, 2.5)
    z_a_attack = clamp(0.78 * z_a + 0.14 * process_a_attack + 0.04 * proc_a_attack + 0.03 * momentum_a + 0.01 * lfms_a, -2.5, 2.5)
    z_h_defence = clamp(0.86 * z_h + 0.14 * process_a_for_home_defence, -2.5, 2.5)
    z_a_defence = clamp(0.86 * z_a + 0.14 * process_h_for_away_defence, -2.5, 2.5)

    # Mild mean reversion prevents multiplicative ratings from drifting away
    # from neutral indefinitely after many noisy single-match updates.
    new_h_atk = clamp(
        float(h_rec["attack_strength"]) * (1.0 + 0.55 * lr_h * z_h_attack) * math.exp(-0.002),
        0.55, 1.85,
    )
    new_a_def = clamp(
        float(a_rec["defense_weakness"]) * (1.0 + 0.45 * lr_a * z_h_defence) * math.exp(-0.002),
        0.55, 1.85,
    )
    new_a_atk = clamp(
        float(a_rec["attack_strength"]) * (1.0 + 0.55 * lr_a * z_a_attack) * math.exp(-0.002),
        0.55, 1.85,
    )
    new_h_def = clamp(
        float(h_rec["defense_weakness"]) * (1.0 + 0.45 * lr_h * z_a_defence) * math.exp(-0.002),
        0.55, 1.85,
    )

    now_iso = datetime.now(timezone.utc).isoformat()
    def update_process_profile(record: Dict[str, Any], side_values: Dict[str, float]) -> Dict[str, Any]:
        previous = record.get("process_profile") if isinstance(record.get("process_profile"), dict) else {}
        count = max(0, int(previous.get("matches") or 0))
        alpha = 1.0 / min(count + 1, 12)
        updated = {
            key: value for key, value in previous.items()
            if key not in ("availability", "matches", "last_updated")
        }
        availability = dict(previous.get("availability") or {})
        for key, value in side_values.items():
            if value is None:
                continue
            old_value = previous.get(key)
            updated[key] = round(float(value) if old_value is None else float(old_value) + alpha * (float(value) - float(old_value)), 4)
            availability[key] = int(availability.get(key) or 0) + 1
        updated["availability"] = availability
        updated["matches"] = count + 1
        updated["last_updated"] = now_iso
        return updated

    h_process_profile = update_process_profile(h_rec, hp)
    a_process_profile = update_process_profile(a_rec, ap)

    def update_discipline_profile(record: Dict[str, Any], side: str) -> Dict[str, Any]:
        previous = record.get("discipline_profile") if isinstance(record.get("discipline_profile"), dict) else {}
        count = max(0, int(previous.get("matches") or 0))
        alpha = 1.0 / min(count + 1, 20)
        result = {key: value for key, value in previous.items()
                  if key not in ("matches", "last_updated")}
        side_key = "HOME" if side == "h" else "AWAY"
        event_red_count = sum(
            1 for event in red_events
            if str(event.get("side_key") or "").upper() == side_key
        )
        observed = {
            "yellow_per_match": pf.get(f"yellow_{side}"),
            "red_per_match": (
                pf.get(f"red_{side}") if pf.get(f"red_{side}") is not None
                else (event_red_count if red_events else None)
            ),
            "fouls_per_match": pf.get(f"fouls_{side}"),
        }
        for key, raw in observed.items():
            try:
                value = float(raw) if raw is not None else None
            except (TypeError, ValueError):
                value = None
            if value is None or not math.isfinite(value):
                continue
            old_value = previous.get(key)
            result[key] = round(value if old_value is None else float(old_value) + alpha * (value - float(old_value)), 4)
        result["matches"] = count + 1
        result["last_updated"] = now_iso
        return result

    h_discipline_profile = update_discipline_profile(h_rec, "h")
    a_discipline_profile = update_discipline_profile(a_rec, "a")

    h_rec.update({
        "league": league_cn if prof["kind"] == "LEAGUE" else (h_rec.get("league") or league_cn),
        "attack_strength": round(new_h_atk, 4),
        "defense_weakness": round(new_h_def, 4),
        "matches_learned": h_n + 1,
        "process_profile": h_process_profile,
        "discipline_profile": h_discipline_profile,
        "last_match_learning_context": {
            "red_card_events": red_events,
            "red_card_learning_reliability": round(red_rel_h, 4),
            "opponent_red_card_learning_reliability": round(red_rel_a, 4),
            "opponent_strength_context": {
                **opponent_context,
                "process_factor_home_attack": round(factor_h_attack, 4),
                "process_factor_away_defence": round(factor_h_for_away_defence, 4),
            },
        },
        "updated_at": now_iso,
    })
    a_rec.update({
        "league": league_cn if prof["kind"] == "LEAGUE" else (a_rec.get("league") or league_cn),
        "attack_strength": round(new_a_atk, 4),
        "defense_weakness": round(new_a_def, 4),
        "matches_learned": a_n + 1,
        "process_profile": a_process_profile,
        "discipline_profile": a_discipline_profile,
        "last_match_learning_context": {
            "red_card_events": red_events,
            "red_card_learning_reliability": round(red_rel_a, 4),
            "opponent_red_card_learning_reliability": round(red_rel_h, 4),
            "opponent_strength_context": {
                **opponent_context,
                "process_factor_away_attack": round(factor_a_attack, 4),
                "process_factor_home_defence": round(factor_a_for_home_defence, 4),
            },
        },
        "updated_at": now_iso,
    })

    ratings_map[home_team] = h_rec
    ratings_map[away_team] = a_rec
    return h_rec, a_rec


async def _promote_ai_estimate_after_real_learning(
    client: httpx.AsyncClient,
    records: List[Dict[str, Any]],
) -> None:
    """Replace a team's weak AI prior with its post-match DFIS learned strength."""
    if not SUPABASE_URL.startswith("http"):
        return
    now = datetime.now(timezone.utc)
    rows = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        name = str(rec.get("team_name") or "").strip()
        try:
            attack = float(rec.get("attack_strength") or 1.0)
            defence_weakness = float(rec.get("defense_weakness") or 1.0)
            learned = max(0, int(rec.get("matches_learned") or 0))
            if not name or learned < 1 or attack <= 0 or defence_weakness <= 0:
                continue
            elo = 1500.0 + 400.0 * math.log10(math.sqrt(attack / defence_weakness))
            elo = max(1050.0, min(1950.0, elo))
            rows.append({
                "team_key": normalize_team_key(name),
                "team_name": name,
                "competition": str(rec.get("league") or ""),
                "elo_rating": round(elo, 1),
                "confidence": round(min(0.60, 0.30 + 0.03 * min(learned, 10)), 3),
                "source": "dfis_learned_override",
                "model": "DFIS-team-ratings-postmatch",
                "evidence": {
                    "matches_learned": learned,
                    "attack_strength": round(attack, 4),
                    "defense_weakness": round(defence_weakness, 4),
                    "supersedes_ai_prior": True,
                },
                "as_of": now.isoformat(),
                "updated_at": now.isoformat(),
                "expires_at": (now + timedelta(days=3650)).isoformat(),
            })
        except (TypeError, ValueError, OverflowError):
            continue
    if not rows:
        return
    try:
        resp = await client.post(
            f"{SUPABASE_URL}/rest/v1/dfis_ai_team_strength_estimates",
            params={"on_conflict":"team_key"},
            headers={**supa_headers(), "Prefer":"resolution=merge-duplicates,return=minimal"},
            json=rows,
        )
        resp.raise_for_status()
        print("DFIS_AI_ELO_PROMOTED_TO_LEARNED", {
            "count":len(rows), "teams":[r["team_name"] for r in rows],
            "samples":[r["evidence"]["matches_learned"] for r in rows],
        }, flush=True)
    except Exception as exc:
        print("DFIS_AI_ELO_PROMOTION_FAILED", type(exc).__name__, str(exc)[:180], flush=True)


async def persist_match_feature_archive(
    client: httpx.AsyncClient,
    match_row: Dict[str, Any],
    snaps: List[Dict[str, Any]],
    ratings_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Upsert one immutable full-time feature record per match."""
    if not snaps:
        return None
    final_meta = get_snap_meta(snaps[-1])
    if not final_meta:
        return None
    def number(key: str) -> Optional[float]:
        raw = final_meta.get(key)
        try:
            return float(raw) if raw is not None else None
        except (TypeError, ValueError):
            return None
    shots_h, shots_a = number("shots_h"), number("shots_a")
    sot_h, sot_a = number("sot_h"), number("sot_a")
    reg_h = match_row.get("regulation_home_score")
    reg_a = match_row.get("regulation_away_score")
    score_target_known = reg_h is not None and reg_a is not None
    target_h = int(reg_h) if score_target_known else None
    target_a = int(reg_a) if score_target_known else None
    # Keep prematch lambdas and 1X2 probabilities paired to one identical snapshot.
    prematch_snap = _get_prematch_snapshot(snaps)
    prematch_expected = _get_prematch_expected_goals(match_row, snaps)
    ml_base_cache = (ratings_map or {}).get("_ml_base_lambda_by_match") or {}
    ml_base = ml_base_cache.get(str(match_row.get("match_id") or ""))
    prematch_meta = get_snap_meta(prematch_snap) if prematch_snap else {}
    matchup_cache = (ratings_map or {}).get("_matchup_context_by_match") or {}
    matchup_context = (
        matchup_cache.get(str(match_row.get("match_id") or ""))
        or prematch_meta.get("opponent_matchup")
        or {}
    )
    player_performances = final_meta.get("player_match_performances") or {}
    tactical_learning_record = build_tactical_matchup_learning_record(
        matchup_context=matchup_context,
        goals_home=target_h,
        goals_away=target_a,
        lambda_home=prematch_expected[0] if prematch_expected else None,
        lambda_away=prematch_expected[1] if prematch_expected else None,
        red_card_events=_red_card_events_from_snaps(snaps),
    )
    feature_data = {
        "opponent_matchup": matchup_context,
        "tactical_matchup_learning": tactical_learning_record,
        "player_performances": player_performances,
        "player_performance_count": len(player_performances),
        "player_performance_source": final_meta.get("player_performance_source"),
        "player_performance_status": final_meta.get("player_performance_status"),
        "player_performance_collected_at": final_meta.get("player_performance_collected_at"),
        "player_performance_backfill_attempted_at": final_meta.get("player_performance_backfill_attempted_at"),
        "player_performance_parser_version": final_meta.get("player_performance_parser_version"),
        "home_starters": prematch_meta.get("home_starters") or final_meta.get("home_starters") or [],
        "away_starters": prematch_meta.get("away_starters") or final_meta.get("away_starters") or [],
        "home_bench": prematch_meta.get("home_bench") or final_meta.get("home_bench") or [],
        "away_bench": prematch_meta.get("away_bench") or final_meta.get("away_bench") or [],
        "home_rotation_count": prematch_meta.get("home_rotation_count", final_meta.get("home_rotation_count")),
        "away_rotation_count": prematch_meta.get("away_rotation_count", final_meta.get("away_rotation_count")),
        "home_lineup_confirmed": bool(prematch_meta.get("lineup_confirmed") or final_meta.get("lineup_confirmed")),
        "baseline_lambda_h": matchup_context.get("baseline_lambda_home"),
        "baseline_lambda_a": matchup_context.get("baseline_lambda_away"),
        "matchup_lambda_h": matchup_context.get("matchup_lambda_home_before_ml"),
        "matchup_lambda_a": matchup_context.get("matchup_lambda_away_before_ml"),
        "opponent_adjustment_factor_h": matchup_context.get("home_lambda_adjustment_factor"),
        "opponent_adjustment_factor_a": matchup_context.get("away_lambda_adjustment_factor"),
        "opponent_model_version": matchup_context.get("model_version"),
        "opponent_matchup_weight": matchup_context.get("matchup_rating_weight"),
        "home_opponent": match_row.get("away_team"),
        "away_opponent": match_row.get("home_team"),
        "prematch_prob_home_zero_goals": prematch_meta.get("prob_home_zero_goals"),
        "prematch_prob_away_zero_goals": prematch_meta.get("prob_away_zero_goals"),
        "prematch_lambda_h": prematch_expected[0] if prematch_expected else None,
        "prematch_lambda_a": prematch_expected[1] if prematch_expected else None,
        "ml_base_lambda_h": (
            ml_base[0] if isinstance(ml_base, (list, tuple)) and len(ml_base) == 2
            else matchup_context.get("matchup_lambda_home_before_ml", prematch_expected[0] if prematch_expected else None)
        ),
        "ml_base_lambda_a": (
            ml_base[1] if isinstance(ml_base, (list, tuple)) and len(ml_base) == 2
            else matchup_context.get("matchup_lambda_away_before_ml", prematch_expected[1] if prematch_expected else None)
        ),
        "prematch_prob_home": prematch_snap.get("prob_home") if prematch_snap else None,
        "prematch_prob_draw": prematch_snap.get("prob_draw") if prematch_snap else None,
        "prematch_prob_away": prematch_snap.get("prob_away") if prematch_snap else None,
        "prematch_score_matrix": {
            str(k): float(v) for k, v in (prematch_snap.get("top_scores") or {}).items()
            if re.fullmatch(r"\d+-\d+", str(k)) and isinstance(v, (int, float))
        } if prematch_snap else {},
        "prematch_overflow_scorelines": prematch_meta.get("overflow_scorelines") or {},
        "prematch_probability_model_version": prematch_meta.get("probability_model_version"),
        "prematch_env_mixture_enabled": bool(prematch_meta.get("prematch_env_mixture_enabled")),
        "prematch_negbin_r_h": prematch_meta.get("negbin_r_h"),
        "prematch_negbin_r_a": prematch_meta.get("negbin_r_a"),
        "prematch_env_coupling_gamma": prematch_meta.get("env_coupling_gamma"),
        "prematch_environment_state_weights": prematch_meta.get("environment_state_weights") or {},
        "prematch_most_likely_score": prematch_meta.get("most_likely_score"),
        "prematch_most_likely_score_probability": prematch_meta.get("most_likely_score_probability"),
        "prematch_openness_score": prematch_meta.get("openness_score"),
        "prematch_uncertainty_score": prematch_meta.get("uncertainty_score"),
        "prematch_probability_calibration": prematch_meta.get("probability_calibration"),
        "prematch_tail_home_win": prematch_meta.get("tail_home_win"),
        "prematch_tail_draw": prematch_meta.get("tail_draw"),
        "prematch_tail_away_win": prematch_meta.get("tail_away_win"),
        "prematch_tail_joint_home_win": prematch_meta.get("tail_joint_home_win"),
        "prematch_tail_joint_draw": prematch_meta.get("tail_joint_draw"),
        "prematch_tail_joint_away_win": prematch_meta.get("tail_joint_away_win"),
        "prematch_lineup_confirmed": bool(prematch_meta.get("lineup_confirmed")),
        "prematch_injury_context": (matchup_context.get("pre_match_context") or {}).get("injury_context"),
        "final_score": {"home": match_row.get("home_score"), "away": match_row.get("away_score")},
        "regulation_score": {"home": target_h, "away": target_a},
        "extra_time_score": {"home": match_row.get("extra_time_home_score"), "away": match_row.get("extra_time_away_score")},
        "penalties_score": {"home": match_row.get("penalties_home_score"), "away": match_row.get("penalties_away_score")},
        "score_target_type": "regulation_90" if score_target_known else "unknown",
        "actual_outcome": (
            "H" if target_h is not None and target_a is not None and target_h > target_a
            else ("A" if target_h is not None and target_a is not None and target_h < target_a
            else ("D" if target_h is not None and target_a is not None else None))
        ),
        "shots_h": shots_h, "shots_a": shots_a,
        "sot_h": sot_h, "sot_a": sot_a,
        "shot_accuracy_h": round(sot_h / shots_h, 4) if sot_h is not None and shots_h and shots_h > 0 else None,
        "shot_accuracy_a": round(sot_a / shots_a, 4) if sot_a is not None and shots_a and shots_a > 0 else None,
        "possession_h": number("poss_h"), "possession_a": number("poss_a"),
        "corners_h": number("corners_h"), "corners_a": number("corners_a"),
        "saves_h": number("saves_h"), "saves_a": number("saves_a"),
        "fouls_h": number("fouls_h"), "fouls_a": number("fouls_a"),
        "offsides_h": number("offsides_h"), "offsides_a": number("offsides_a"),
        "pass_pct_h": number("pass_pct_h"), "pass_pct_a": number("pass_pct_a"),
        "yellow_h": number("yellow_h"), "yellow_a": number("yellow_a"),
        "goals_h": target_h,
        "goals_a": target_a,
        "home_scoreless_actual": target_h == 0 if score_target_known else None,
        "away_scoreless_actual": target_a == 0 if score_target_known else None,
        "goal_residual_h": round(target_h - prematch_expected[0], 4) if score_target_known and prematch_expected else None,
        "goal_residual_a": round(target_a - prematch_expected[1], 4) if score_target_known and prematch_expected else None,
        "proxy_xg_h": number("proxy_xg_h"), "proxy_xg_a": number("proxy_xg_a"),
        "comeback_momentum_snapshots": [
            get_snap_meta(s).get("comeback_momentum")
            for s in snaps if get_snap_meta(s).get("comeback_momentum")
        ],
        "red_h": number("red_h"), "red_a": number("red_a"),
        "red_card_events": _red_card_events_from_snaps(snaps),
        "feature_source": "final_provider_snapshot",
        "learning_pipeline_version": "DFIS-postmatch-v3-multidimensional",
        "learning_eligible": bool(prematch_expected is not None and score_target_known),
        "learning_block_reason": (
            "missing_regulation_score" if not score_target_known
            else (None if prematch_expected is not None else "missing_valid_prematch_expected_goals_snapshot")
        ),
        "model_version": "DFIS-feature-archive-v3-conservative-matchup",
    }
    row = {
        "match_id": str(match_row.get("match_id") or ""),
        "match_date": match_row.get("match_date"),
        "league": match_row.get("league"),
        "home_team": match_row.get("home_team"),
        "away_team": match_row.get("away_team"),
        "feature_data": feature_data,
        "source": "DFIS_final_snapshot",
    }
    if not row["match_id"] or not row["home_team"] or not row["away_team"]:
        return None
    headers = dict(supa_headers())
    headers["Prefer"] = "resolution=merge-duplicates,return=representation"
    try:
        resp = await client.post(
            f"{SUPABASE_URL}/rest/v1/match_feature_archive?on_conflict=match_id",
            headers=headers,
            json=[row],
        )
        resp.raise_for_status()
        # Keep the in-process archive cache coherent with the persisted row.
        # This matters when a player-performance backfill runs earlier in the same
        # tick: subsequent fixtures must be able to consume the newly archived
        # performances immediately, without waiting for the next fetch_existing_data().
        if ratings_map is not None:
            archive_cache = ratings_map.setdefault("_match_feature_archive", [])
            archive_cache[:] = [
                item for item in archive_cache
                if str(item.get("match_id") or "") != row["match_id"]
            ]
            archive_cache.append(row)
            archive_cache.sort(
                key=lambda item: str(item.get("match_date") or ""),
                reverse=True,
            )
        return {"match_id": row["match_id"], "archived": True, "feature_quality": (
            "observed" if shots_h is not None and shots_a is not None and sot_h is not None and sot_a is not None else "partial"
        )}
    except Exception as exc:
        return {"match_id": row["match_id"], "archived": False, "error": f"{type(exc).__name__}: {exc}"}



async def backfill_recent_player_performances(
    client: httpx.AsyncClient,
    now_utc: datetime,
    existing_matches: Dict[str, Dict[str, Any]],
    existing_snaps: Dict[str, List[Dict[str, Any]]],
    ratings_map: Dict[str, Any],
    force_match_ids: Optional[set] = None,
) -> Dict[str, Any]:
    """Recover missing player match rows from ESPN without re-running team learning."""
    archive_rows = (ratings_map or {}).get("_match_feature_archive") or []
    archive_by_id = {
        str(row.get("match_id") or ""): row
        for row in archive_rows if isinstance(row, dict)
    }
    cutoff = now_utc - timedelta(hours=36)
    candidates: List[Dict[str, Any]] = []
    for match_row in existing_matches.values():
        if str(match_row.get("status") or "").upper() != "FINISHED":
            continue
        match_id = str(match_row.get("match_id") or "")
        if not match_id:
            continue
        try:
            match_date = _parse_iso_utc(str(match_row.get("match_date") or ""))
        except Exception:
            continue
        forced_refresh = bool(force_match_ids and match_id in force_match_ids)
        if match_date is None or (
            not forced_refresh and (match_date < cutoff or match_date > now_utc + timedelta(hours=2))
        ):
            continue
        archive = archive_by_id.get(match_id) or {}
        feature_data = archive.get("feature_data") or {}
        try:
            existing_count = int(feature_data.get("player_performance_count") or 0)
        except (TypeError, ValueError):
            existing_count = 0
        parser_version = feature_data.get("player_performance_parser_version")
        team_names = {
            str(match_row.get("home_team") or "").strip().lower(),
            str(match_row.get("away_team") or "").strip().lower(),
        }
        is_manchester_city = bool(
            team_names.intersection({"man city", "manchester city", "manchester city fc"})
        )
        # One-time targeted refresh: re-read existing Man City match archives with
        # the nested ESPN parser, but never create a second match/archive row.
        parser_v4 = "espn-rosters-v4-nested"
        if not forced_refresh and parser_version == parser_v4 and (
            existing_count > 0 or feature_data.get("player_performance_status") == "collected"
        ):
            continue
        if not forced_refresh and parser_version == "espn-rosters-v3" and not is_manchester_city and (
            existing_count > 0 or feature_data.get("player_performance_status") == "collected"
        ):
            continue
        attempted = (
            feature_data.get("player_performance_backfill_attempted_at")
            or feature_data.get("player_performance_collected_at")
        )
        if attempted and not forced_refresh:
            # Preserve the legacy v3 six-hour retry cadence for non-Man-City archives.
            # The one-time Man City parser upgrade and v4 empty/failure retries must
            # remain responsive so later fixtures can receive complete player profiles.
            retry_cooldown = (
                timedelta(hours=6)
                if parser_version == "espn-rosters-v3" and not is_manchester_city
                else timedelta(minutes=15)
            )
            try:
                attempted_at = _parse_iso_utc(str(attempted))
                if attempted_at and now_utc - attempted_at < retry_cooldown:
                    continue
            except Exception:
                pass
        snaps = existing_snaps.get(match_id) or []
        league_name = str(match_row.get("league") or "").strip()
        league_aliases = {
            "Premier League": "eng.1", "英超": "eng.1",
            "La Liga": "esp.1", "西甲": "esp.1",
            "Serie A": "ita.1", "意甲": "ita.1",
            "Bundesliga": "ger.1", "德甲": "ger.1",
            "Ligue 1": "fra.1", "法甲": "fra.1",
        }
        league_slug = LEAGUE_CN_TO_SLUG.get(league_name) or league_aliases.get(league_name)
        event_id = match_id.replace("espn_", "").strip()
        if snaps and league_slug and event_id.isdigit():
            candidates.append({
                "match": match_row, "match_id": match_id, "snaps": snaps,
                "league_slug": league_slug, "event_id": event_id,
            })

    semaphore = asyncio.Semaphore(3)

    async def backfill_one(item: Dict[str, Any]) -> Dict[str, Any]:
        async with semaphore:
            match_id = item["match_id"]
            snaps = item["snaps"]
            final_snap = snaps[-1]
            top_scores = dict(final_snap.get("top_scores") or {})
            meta = dict(top_scores.get("_dfis_meta") or {})
            error = None
            try:
                url = f"{ESPN_BASE}/{item['league_slug']}/summary?event={item['event_id']}"
                response = await client.get(url, timeout=10.0, headers=ESPN_HEADERS)
                if response.status_code != 200:
                    status = "fetch_failed"
                    performances: Dict[str, Dict[str, Any]] = {}
                    error = f"ESPN_HTTP_{response.status_code}"
                else:
                    summary = response.json()
                    home_team_id = ""
                    competitions = ((summary.get("header") or {}).get("competitions")) or []
                    if competitions:
                        for competitor in competitions[0].get("competitors") or []:
                            if competitor.get("homeAway") == "home":
                                home_team_id = str((competitor.get("team") or {}).get("id") or "")
                                break
                    performances = extract_player_match_performances(summary, home_team_id)
                    status = "collected" if performances else "no_player_rows"
            except Exception as exc:
                status = "fetch_failed"
                performances = {}
                error = f"{type(exc).__name__}: {exc}"

            attempted_at = now_utc.isoformat()
            meta["player_match_performances"] = performances
            meta["player_performance_count"] = len(performances)
            meta["player_performance_status"] = status
            meta["player_performance_source"] = (
                "ESPN_summary_rosters_v4" if performances else None
            )
            meta["player_performance_collected_at"] = attempted_at
            meta["player_performance_backfill_attempted_at"] = attempted_at
            meta["player_performance_parser_version"] = "espn-rosters-v4-nested"
            if error:
                meta["player_performance_backfill_error"] = error[:240]
            else:
                meta.pop("player_performance_backfill_error", None)
            top_scores["_dfis_meta"] = meta
            created_at = str(final_snap.get("created_at") or "")
            if not created_at:
                return {"match_id": match_id, "status": "snapshot_missing_created_at"}
            query = (
                f"match_id=eq.{urllib.parse.quote(match_id, safe='')}"
                f"&created_at=eq.{urllib.parse.quote(created_at, safe='')}"
            )
            try:
                patch = await client.patch(
                    f"{SUPABASE_URL}/rest/v1/prediction_snapshots?{query}",
                    headers=supa_headers(),
                    json={"top_scores": top_scores},
                )
                ensure_successful_writes((("player performance backfill snapshot", patch),), match_id)
                final_snap["top_scores"] = top_scores
                archive_result = await persist_match_feature_archive(
                    client, item["match"], snaps, ratings_map
                )
                return {
                    "match_id": match_id,
                    "status": status,
                    "player_count": len(performances),
                    "archive": bool(archive_result and archive_result.get("archived")),
                }
            except Exception as exc:
                return {
                    "match_id": match_id,
                    "status": "persist_failed",
                    "player_count": len(performances),
                    "error": f"{type(exc).__name__}: {exc}"[:240],
                }

    results = await asyncio.gather(*(backfill_one(item) for item in candidates))
    return {
        "attempted": len(results),
        "collected_matches": sum(1 for row in results if row.get("status") == "collected"),
        "player_rows": sum(int(row.get("player_count") or 0) for row in results),
        "no_player_rows": sum(1 for row in results if row.get("status") == "no_player_rows"),
        "failed": sum(1 for row in results if row.get("status") in ("fetch_failed", "persist_failed")),
        "details": results,
    }

def _mark_global_elo_dirty_for_finished_match(match_row: Dict[str, Any]) -> bool:
    global _GLOBAL_ELO_DIRTY_AT
    match_key = historical_match_snapshot_key(
        match_row.get("match_date"),
        match_row.get("home_team"),
        match_row.get("away_team"),
    )
    if not match_key:
        return False
    cached = ((_GLOBAL_ELO_CACHE or {}).get("match_snapshots") or {}).get(match_key)
    if isinstance(cached, dict):
        try:
            same_score = (
                int(cached.get("home_score")) == int(match_row.get("home_score"))
                and int(cached.get("away_score")) == int(match_row.get("away_score"))
            )
        except (TypeError, ValueError):
            same_score = False
        if same_score:
            return False
    # Do not keep moving the debounce deadline when the same pending result is
    # retried by the finished-match poller.
    if _GLOBAL_ELO_DIRTY_AT is None:
        _GLOBAL_ELO_DIRTY_AT = datetime.now(timezone.utc)
    return True


async def persist_learned_match(
    client: httpx.AsyncClient,
    match_row: Dict[str, Any],
    snaps: List[Dict[str, Any]],
    ratings_map: Dict[str, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if match_row.get("status") != "FINISHED":
        return None

    archive_result = await persist_match_feature_archive(client, match_row, snaps, ratings_map)
    canonical_sync = await sync_finished_match_to_canonical_table(client, match_row)
    # A verified final result is Elo evidence even when its provider fixture
    # has no match_sources mapping into the normalized matches table.
    # Rebuild only when this fixture/result is not already in the Elo cache.
    _mark_global_elo_dirty_for_finished_match(match_row)
    if match_row.get("is_learned"):
        return {
            "match_id": match_row.get("match_id"),
            "archive": archive_result,
            "canonical_sync": canonical_sync,
            "already_learned": True,
        }

    raw_home_team = str(match_row.get("home_team") or "").strip()
    raw_away_team = str(match_row.get("away_team") or "").strip()
    identity_aliases = (ratings_map or {}).get("_team_aliases") or {}
    home_team = canonical_team_name(raw_home_team, identity_aliases)
    away_team = canonical_team_name(raw_away_team, identity_aliases)
    if not home_team or not away_team or canonical_team_key(home_team, identity_aliases) == canonical_team_key(away_team, identity_aliases):
        return None

    prematch_expected = _get_prematch_expected_goals(match_row, snaps)
    if prematch_expected is None:
        # Keep the verified full-time archive, but make the blocked learning
        # state explicit. The FINISHED polling path retries this match on later
        # syncs; it must never fabricate a prematch target from the final score.
        return {
            "status": "pending",
            "match_id": match_row.get("match_id"),
            "archive": archive_result,
            "learning_block_reason": "missing_valid_prematch_expected_goals_snapshot",
            "retry_on_next_sync": True,
        }
    exp_h, exp_a = prematch_expected
    reg_h = match_row.get("regulation_home_score")
    reg_a = match_row.get("regulation_away_score")
    if reg_h is None or reg_a is None:
        return {
            "status": "pending", "match_id": match_row.get("match_id"),
            "archive": archive_result, "canonical_sync": canonical_sync,
            "learning_block_reason": "missing_regulation_score",
            "retry_on_next_sync": True,
        }
    act_h, act_a = int(reg_h), int(reg_a)
    prematch_snapshot = _get_prematch_snapshot(snaps)
    prematch_meta = get_snap_meta(prematch_snapshot) if prematch_snapshot else {}
    opponent_matchup_context = prematch_meta.get("opponent_matchup")
    if not isinstance(opponent_matchup_context, dict) or not opponent_matchup_context:
        for archived in (ratings_map or {}).get("_match_feature_archive") or []:
            if str(archived.get("match_id") or "") == str(match_row.get("match_id") or ""):
                archived_features = archived.get("feature_data") or {}
                candidate_context = archived_features.get("opponent_matchup")
                if isinstance(candidate_context, dict):
                    opponent_matchup_context = candidate_context
                break
    if not isinstance(opponent_matchup_context, dict):
        opponent_matchup_context = {}
    has_red = _has_red_card_in_snaps(snaps)
    red_card_events = _red_card_events_from_snaps(snaps)

    # ratings_map also contains reserved cache entries such as
    # _match_feature_archive (a list), not only per-team rating dictionaries.
    # Clone team/dict records while preserving non-dict cache values unchanged.
    working_ratings = {
        k: dict(v) if isinstance(v, dict) else v
        for k, v in ratings_map.items()
    }
    h_rec, a_rec = compute_updated_ratings_pair(
        home_team=home_team,
        away_team=away_team,
        league_cn=str(match_row.get("league") or ""),
        exp_h=exp_h,
        exp_a=exp_a,
        actual_h=act_h,
        actual_a=act_a,
        ratings_map=working_ratings,
        has_red_card=has_red,
        red_card_events=red_card_events,
        opponent_matchup_context=opponent_matchup_context,
        process_features=(
            {
                "shots_h": get_snap_meta(snaps[-1]).get("shots_h"),
                "shots_a": get_snap_meta(snaps[-1]).get("shots_a"),
                "sot_h": get_snap_meta(snaps[-1]).get("sot_h"),
                "sot_a": get_snap_meta(snaps[-1]).get("sot_a"),
                "possession_h": get_snap_meta(snaps[-1]).get("poss_h"),
                "possession_a": get_snap_meta(snaps[-1]).get("poss_a"),
                "corners_h": get_snap_meta(snaps[-1]).get("corners_h"),
                "corners_a": get_snap_meta(snaps[-1]).get("corners_a"),
                "saves_h": get_snap_meta(snaps[-1]).get("saves_h"),
                "saves_a": get_snap_meta(snaps[-1]).get("saves_a"),
                "fouls_h": get_snap_meta(snaps[-1]).get("fouls_h"),
                "fouls_a": get_snap_meta(snaps[-1]).get("fouls_a"),
                "yellow_h": get_snap_meta(snaps[-1]).get("yellow_h"),
                "yellow_a": get_snap_meta(snaps[-1]).get("yellow_a"),
                "red_h": get_snap_meta(snaps[-1]).get("red_h"),
                "red_a": get_snap_meta(snaps[-1]).get("red_a"),
                "offsides_h": get_snap_meta(snaps[-1]).get("offsides_h"),
                "offsides_a": get_snap_meta(snaps[-1]).get("offsides_a"),
                "pass_pct_h": get_snap_meta(snaps[-1]).get("pass_pct_h"),
                "pass_pct_a": get_snap_meta(snaps[-1]).get("pass_pct_a"),
                "proxy_xg_h": get_snap_meta(snaps[-1]).get("proxy_xg_h"),
                "proxy_xg_a": get_snap_meta(snaps[-1]).get("proxy_xg_a"),
                "momentum_signal_h": max((float((get_snap_meta(s).get("comeback_momentum") or {}).get("momentum_multiplier_h") or 1.0) - 1.0 for s in snaps), default=0.0),
                "momentum_signal_a": max((float((get_snap_meta(s).get("comeback_momentum") or {}).get("momentum_multiplier_a") or 1.0) - 1.0 for s in snaps), default=0.0),
                "lead_fragility_signal_h": max((float((((get_snap_meta(s).get("lead_fragility_momentum_shift") or {}).get("home") or {}).get("fragility") or 0.0)) if (((get_snap_meta(s).get("lead_fragility_momentum_shift") or {}).get("home") or {}).get("status") == "opponent_lead_fragile") else 0.0 for s in snaps), default=0.0),
                "lead_fragility_signal_a": max((float((((get_snap_meta(s).get("lead_fragility_momentum_shift") or {}).get("away") or {}).get("fragility") or 0.0)) if (((get_snap_meta(s).get("lead_fragility_momentum_shift") or {}).get("away") or {}).get("status") == "opponent_lead_fragile") else 0.0 for s in snaps), default=0.0),
            } if snaps else None
        ),
    )

    # Commit both team ratings and the learned flag in one database transaction.
    # The RPC also checks the expected prior sample counts to prevent stale
    # concurrent workers from overwriting a newer team rating.
    expected_home_matches = max(0, int(h_rec.get("matches_learned") or 1) - 1)
    expected_away_matches = max(0, int(a_rec.get("matches_learned") or 1) - 1)
    try:
        commit_resp = await client.post(
            f"{SUPABASE_URL}/rest/v1/rpc/dfis_commit_match_learning",
            headers=supa_headers(),
            json={
                "p_match_id": str(match_row["match_id"]),
                "p_home_rating": h_rec,
                "p_away_rating": a_rec,
                "p_expected_home_matches": expected_home_matches,
                "p_expected_away_matches": expected_away_matches,
            },
        )
        commit_resp.raise_for_status()
        commit_result = commit_resp.json()
        if isinstance(commit_result, list) and commit_result:
            commit_result = commit_result[0]
        commit_status = (commit_result or {}).get("status")
        if commit_status == "already_learned":
            match_row["is_learned"] = True
            return {
                "match_id": match_row.get("match_id"),
                "archive": archive_result,
                "status": "already_learned",
                "already_learned": True,
            }
        if commit_status == "stale_rating_state":
            return {
                "status": "retry",
                "match_id": match_row.get("match_id"),
                "error": "球队评级已被其他学习任务更新；本场未写入，请在下一轮重新读取评级后重试。",
            }
        if commit_status != "learned":
            return {
                "status": "error",
                "match_id": match_row.get("match_id"),
                "error": f"数据库未确认学习事务提交：{commit_result}",
            }
    except Exception as exc:
        return {
            "status": "error",
            "match_id": match_row.get("match_id"),
            "error": f"学习事务未完成：{type(exc).__name__}: {exc}",
        }
    ratings_map[home_team] = h_rec
    ratings_map[away_team] = a_rec
    # The transactional team_ratings write is authoritative. Mirror the
    # learned values over any cached AI-only seed as a durable promotion.
    await _promote_ai_estimate_after_real_learning(client, [h_rec, a_rec])
    match_row["is_learned"] = True

    return {
        "status": "learned",
        "match_id": match_row["match_id"],
        "archive": archive_result,
        "canonical_sync": canonical_sync,
        "match": f"{home_team} {act_h}-{act_a} {away_team}",
        "expected": f"{exp_h:.2f}-{exp_a:.2f}",
        "red_card_discounted": has_red,
        "red_card_events_used": red_card_events,
        "home_rating": f"攻{h_rec['attack_strength']}/守{h_rec['defense_weakness']} (n={h_rec['matches_learned']})",
        "away_rating": f"攻{a_rec['attack_strength']}/守{a_rec['defense_weakness']} (n={a_rec['matches_learned']})",
    }


def estimate_base_lambdas(
    comp: Dict[str, Any],
    home_comp: Dict[str, Any],
    away_comp: Dict[str, Any],
    home_team: str = "",
    away_team: str = "",
    home_form: Optional[Dict[str, Any]] = None,
    away_form: Optional[Dict[str, Any]] = None,
    ratings_map: Optional[Dict[str, Dict[str, Any]]] = None,
    league_slug: str = "",
    league_cn: str = "",
    match_id: str = "",
    match_context: Optional[Dict[str, Any]] = None,
) -> Tuple[float, float]:
    prof = get_comp_profile(league_slug, league_cn)
    raw_avg_h = float(prof["avg_h"])
    raw_avg_a = float(prof["avg_a"])
    neutral_site = bool((match_context or {}).get("neutral_site"))
    venue_advantage_side = str(
        (match_context or {}).get("venue_advantage_side") or "home"
    ).strip().casefold()
    avg_h, avg_a = neutral_site_goal_baselines(
        raw_avg_h, raw_avg_a,
        neutral_site=neutral_site,
        venue_advantage_side=venue_advantage_side,
    )
    is_cup = prof["kind"] == "CUP"

    hf = home_form or {}
    af = away_form or {}

    # Recent form is evaluated independently per side and shrunk by the
    # number of usable recent matches. Missing form on one side no longer
    # discards the other team's valid information.
    form_result = calculate_recent_form_lambdas(
        avg_h, avg_a, hf, af, is_cup=is_cup
    )
    lam_h = float(form_result["lambda_home"])
    lam_a = float(form_result["lambda_away"])
    context_result = apply_pre_match_context(
        lam_h, lam_a,
        home_profile=(ratings_map or {}).get("_feature_profiles", {}).get(
            canonical_team_name(home_team, (ratings_map or {}).get("_team_aliases") or {})
        ),
        away_profile=(ratings_map or {}).get("_feature_profiles", {}).get(
            canonical_team_name(away_team, (ratings_map or {}).get("_team_aliases") or {})
        ),
        all_profiles=(ratings_map or {}).get("_feature_profiles", {}),
        home_schedule=(match_context or {}).get("home_schedule"),
        away_schedule=(match_context or {}).get("away_schedule"),
        home_lineup=(match_context or {}).get("home_lineup"),
        away_lineup=(match_context or {}).get("away_lineup"),
        injury_context=(match_context or {}).get("injury_context"),
        player_profiles=(match_context or {}).get("player_profiles"),
        lineup_confirmed=bool((match_context or {}).get("lineup_confirmed")),
    )
    context_result["lineup_confirmed"] = bool((match_context or {}).get("lineup_confirmed"))
    lam_h = float(context_result["lambda_home"])
    lam_a = float(context_result["lambda_away"])
    form_h_atk = float(form_result["home_attack_effective_factor"])
    form_a_def = float(form_result["away_defence_effective_factor"])
    form_a_atk = float(form_result["away_attack_effective_factor"])
    form_h_def = float(form_result["home_defence_effective_factor"])

    elo_meta = (ratings_map or {}).get("_global_elo") or {}
    team_aliases = {
        **((ratings_map or {}).get("_team_aliases") or {}),
        **(elo_meta.get("aliases") or {}),
    }
    team_rating_lookup = build_team_record_lookup(
        ratings_map,
        aliases=team_aliases,
    )
    hr = team_rating_lookup.get(normalize_team_key(home_team)) or {}
    ar = team_rating_lookup.get(normalize_team_key(away_team)) or {}
    h_n = max(0, int(hr.get("matches_learned") or 0))
    a_n = max(0, int(ar.get("matches_learned") or 0))

    # Each team's rating is shrunk independently toward league average.
    # A known attack can still count against an opponent with little/no history.
    h_rel = h_n / (h_n + 5.0) if h_n else 0.0
    a_rel = a_n / (a_n + 5.0) if a_n else 0.0
    h_atk_raw = clamp(float(hr.get("attack_strength") or 1.0), 0.60, 1.75)
    h_def_raw = clamp(float(hr.get("defense_weakness") or 1.0), 0.60, 1.75)
    a_atk_raw = clamp(float(ar.get("attack_strength") or 1.0), 0.60, 1.75)
    a_def_raw = clamp(float(ar.get("defense_weakness") or 1.0), 0.60, 1.75)

    h_atk_eff = 1.0 + h_rel * (h_atk_raw - 1.0)
    h_def_eff = 1.0 + h_rel * (h_def_raw - 1.0)
    a_atk_eff = 1.0 + a_rel * (a_atk_raw - 1.0)
    a_def_eff = 1.0 + a_rel * (a_def_raw - 1.0)

    # Preserve the existing expected-goals engine as the baseline. Apply a
    # conservative, neutral-centred opponent adjustment instead of replacing
    # the baseline with a second independently estimated lambda. This limits
    # double-counting between recent form and long-run team ratings.
    baseline_lambda_h = lam_h
    baseline_lambda_a = lam_a
    matchup_factor_h = h_atk_eff * a_def_eff
    matchup_factor_a = a_atk_eff * h_def_eff
    max_matchup_weight = 0.30 if is_cup else 0.35
    w_learn = max_matchup_weight * max(h_rel, a_rel)
    raw_adj_h = 1.0 + w_learn * (matchup_factor_h - 1.0)
    raw_adj_a = 1.0 + w_learn * (matchup_factor_a - 1.0)
    # Guard against unstable ratings while the sample is still developing.
    adjustment_h = clamp(raw_adj_h, 0.78, 1.22)
    adjustment_a = clamp(raw_adj_a, 0.78, 1.22)
    lam_h = baseline_lambda_h * adjustment_h
    lam_a = baseline_lambda_a * adjustment_a

    # Retrieve prior direct meetings from the full-time archive. Use only matches
    # strictly earlier than this kickoff and never include the current match.
    archive_rows = (ratings_map or {}).get("_match_feature_archive", [])
    target_date = _parse_iso_utc(str((match_context or {}).get("match_date") or ""))
    h2h_rows = []
    for archived in archive_rows:
        if target_date is None:
            break
        if str(archived.get("match_id") or "") == str(match_id):
            continue
        row_date = _parse_iso_utc(str(archived.get("match_date") or ""))
        if target_date is not None and (row_date is None or row_date >= target_date):
            continue
        pair = {
            canonical_team_key(archived.get("home_team"), team_aliases),
            canonical_team_key(archived.get("away_team"), team_aliases),
        }
        target_pair = {
            canonical_team_key(home_team, team_aliases),
            canonical_team_key(away_team, team_aliases),
        }
        if pair != target_pair:
            continue
        fd = archived.get("feature_data") or {}
        # Require a genuine saved prematch expectation and a valid final score.
        if fd.get("prematch_lambda_h") is None or fd.get("prematch_lambda_a") is None:
            continue
        h2h_rows.append((archived, fd))
    h2h_rows = h2h_rows[:8]
    h2h_n = len(h2h_rows)
    h2h_home_signal = h2h_away_signal = 0.0
    if h2h_n >= 2:
        weighted = []
        for archived, fd in h2h_rows:
            old_home = canonical_team_key(archived.get("home_team"), team_aliases)
            home_is_old_home = old_home == canonical_team_key(home_team, team_aliases)
            own_key = "goal_residual_h" if home_is_old_home else "goal_residual_a"
            opp_key = "goal_residual_a" if home_is_old_home else "goal_residual_h"
            own_lam_key = "prematch_lambda_h" if home_is_old_home else "prematch_lambda_a"
            opp_lam_key = "prematch_lambda_a" if home_is_old_home else "prematch_lambda_h"
            try:
                own_res = float(fd.get(own_key)) / max(0.5, float(fd.get(own_lam_key)))
                opp_res = float(fd.get(opp_key)) / max(0.5, float(fd.get(opp_lam_key)))
            except (TypeError, ValueError):
                continue
            age_days = max(0.0, (target_date - _parse_iso_utc(str(archived.get("match_date") or ""))).total_seconds() / 86400.0) if target_date and _parse_iso_utc(str(archived.get("match_date") or "")) else 3650.0
            weight = math.exp(-age_days / 730.0)
            weighted.append((own_res, opp_res, weight))
        if weighted:
            total_w = sum(x[2] for x in weighted)
            h2h_home_signal = sum(x[0] * x[2] for x in weighted) / total_w
            h2h_away_signal = sum(x[1] * x[2] for x in weighted) / total_w
            h2h_reliability = min(0.65, len(weighted) / (len(weighted) + 3.0))
            # Direct meetings are matchup-specific evidence, capped at +/-2.5%.
            lam_h *= clamp(1.0 + 0.025 * h2h_reliability * h2h_home_signal, 0.975, 1.025)
            lam_a *= clamp(1.0 + 0.025 * h2h_reliability * h2h_away_signal, 0.975, 1.025)
        else:
            h2h_reliability = 0.0
    else:
        h2h_reliability = 0.0

    # Build diagnostic-only, as-of-kickoff tactical features. These are archived
    # for future rolling validation and do not modify either production lambda.
    tactical_matchup = build_tactical_matchup_context(
        home_team=home_team,
        away_team=away_team,
        league=league_cn or league_slug,
        target_date=(match_context or {}).get("match_date"),
        archive_rows=archive_rows,
        target_match_id=match_id,
    )

    # Store the exact pre-match matchup context for the immutable match archive.
    matchup_context = {
        "model_version": "DFIS-opponent-matchup-v5-neutral-site-tier-context",
        "neutral_site": neutral_site,
        "venue_advantage_side": venue_advantage_side,
        "venue_name": str((match_context or {}).get("venue_name") or ""),
        "league_avg_home_goals_raw": round(raw_avg_h, 4),
        "league_avg_away_goals_raw": round(raw_avg_a, 4),
        "league_avg_home_goals_effective": round(avg_h, 4),
        "league_avg_away_goals_effective": round(avg_a, 4),
        "tactical_matchup": tactical_matchup,
        "head_to_head_matches_used": h2h_n,
        "head_to_head_reliability": round(h2h_reliability, 4),
        "head_to_head_home_signal": round(h2h_home_signal, 4),
        "head_to_head_away_signal": round(h2h_away_signal, 4),
        "baseline_lambda_home": round(baseline_lambda_h, 4),
        "baseline_lambda_away": round(baseline_lambda_a, 4),
        "home_matchup_factor": round(matchup_factor_h, 4),
        "away_matchup_factor": round(matchup_factor_a, 4),
        "home_lambda_adjustment_factor": round(adjustment_h, 4),
        "away_lambda_adjustment_factor": round(adjustment_a, 4),
        "home_lambda_adjustment_delta": round(lam_h - baseline_lambda_h, 4),
        "away_lambda_adjustment_delta": round(lam_a - baseline_lambda_a, 4),
        "league_avg_home_goals": round(avg_h, 4),
        "league_avg_away_goals": round(avg_a, 4),
        "home_attack_strength_raw": round(h_atk_raw, 4),
        "home_defense_weakness_raw": round(h_def_raw, 4),
        "away_attack_strength_raw": round(a_atk_raw, 4),
        "away_defense_weakness_raw": round(a_def_raw, 4),
        "home_attack_reliability": round(h_rel, 4),
        "home_defense_reliability": round(h_rel, 4),
        "away_attack_reliability": round(a_rel, 4),
        "away_defense_reliability": round(a_rel, 4),
        "home_attack_effective": round(h_atk_eff, 4),
        "home_defense_weakness_effective": round(h_def_eff, 4),
        "away_attack_effective": round(a_atk_eff, 4),
        "away_defense_weakness_effective": round(a_def_eff, 4),
        "home_recent_attack_factor": round(form_h_atk, 4),
        "home_recent_defence_factor": round(form_h_def, 4),
        "away_recent_attack_factor": round(form_a_atk, 4),
        "away_recent_defence_factor": round(form_a_def, 4),
        "home_recent_matches_used": int(form_result["home_matches_used"]),
        "away_recent_matches_used": int(form_result["away_matches_used"]),
        "home_recent_opponent_strength_coverage": int(hf.get("opponent_strength_coverage") or 0),
        "away_recent_opponent_strength_coverage": int(af.get("opponent_strength_coverage") or 0),
        "home_recent_global_elo_opponents_used": int(hf.get("global_elo_opponents_used") or 0),
        "away_recent_global_elo_opponents_used": int(af.get("global_elo_opponents_used") or 0),
        "home_recent_elo_snapshots_used": int(hf.get("global_elo_snapshot_matches_used") or 0),
        "away_recent_elo_snapshots_used": int(af.get("global_elo_snapshot_matches_used") or 0),
        "home_recent_elo_snapshots_missing": int(hf.get("global_elo_snapshot_matches_missing") or 0),
        "away_recent_elo_snapshots_missing": int(af.get("global_elo_snapshot_matches_missing") or 0),
        "home_recent_elo_snapshot_details": hf.get("global_elo_snapshot_details") or [],
        "away_recent_elo_snapshot_details": af.get("global_elo_snapshot_details") or [],
        "home_recent_form_source_competitions": hf.get("source_competitions") or [],
        "away_recent_form_source_competitions": af.get("source_competitions") or [],
        "home_current_domestic_elo_league": hf.get("latest_domestic_elo_league"),
        "away_current_domestic_elo_league": af.get("latest_domestic_elo_league"),
        "home_current_domestic_assignment_source": hf.get("latest_domestic_assignment_source"),
        "away_current_domestic_assignment_source": af.get("latest_domestic_assignment_source"),
        "home_recent_form_reliability": form_result["home_form_reliability"],
        "home_recent_defence_reliability": form_result["home_defence_reliability"],
        "away_recent_form_reliability": form_result["away_form_reliability"],
        "away_recent_defence_reliability": form_result["away_defence_reliability"],
        "recent_form_weight": form_result["form_weight"],
        "pre_match_context": context_result,
        "away_recent_defence_factor": round(form_a_def, 4),
        "away_recent_attack_factor": round(form_a_atk, 4),
        "home_recent_defence_factor": round(form_h_def, 4),
        "home_discipline_profile": hr.get("discipline_profile") or {},
        "away_discipline_profile": ar.get("discipline_profile") or {},
        "home_process_profile": hr.get("process_profile") or {},
        "away_process_profile": ar.get("process_profile") or {},
        "home_matches_learned": h_n,
        "away_matches_learned": a_n,
        "matchup_lambda_home_before_ml": round(lam_h, 4),
        "matchup_lambda_away_before_ml": round(lam_a, 4),
        "matchup_rating_weight": round(w_learn, 4),
    }

    # Global Elo is a slow, sample-shrunk club-strength prior. For validated
    # cross-tier bridges and same-league matchups it can adjust both scoring
    # means (and therefore the total); unlinked cross-country pairs retain the
    # conservative share-only fallback. It does not write into local ratings.
    current_league_overrides = {
        team: form.get("latest_domestic_elo_league")
        for team, form in ((home_team, hf), (away_team, af))
        if form.get("latest_domestic_elo_league")
    }
    # Estimate how much independent evidence supports the direction of the
    # already-built lambda pair. This is used only when it conflicts with a
    # verified tier prior; it does not change the form, lineup or ML models.
    home_form_evidence = max(
        float(form_result.get("home_form_reliability") or 0.0),
        float(form_result.get("home_defence_reliability") or 0.0),
    )
    away_form_evidence = max(
        float(form_result.get("away_form_reliability") or 0.0),
        float(form_result.get("away_defence_reliability") or 0.0),
    )
    paired_form_evidence = math.sqrt(max(0.0, home_form_evidence * away_form_evidence))
    paired_local_rating_evidence = math.sqrt(max(0.0, h_rel * a_rel))

    def _confirmed_lineup_evidence(lineup_context: Dict[str, Any]) -> bool:
        own = lineup_context.get("own_lineup") or {}
        try:
            starter_count = int(own.get("starter_count") or 0)
        except (TypeError, ValueError):
            starter_count = 0
        return (
            starter_count >= 10
            and own.get("confidence") not in ("missing", "low_confidence")
        )

    home_lineup_known = _confirmed_lineup_evidence(
        context_result.get("home_lineup_context") or {}
    )
    away_lineup_known = _confirmed_lineup_evidence(
        context_result.get("away_lineup_context") or {}
    )
    # Merely receiving two complete XIs is not evidence that the weaker
    # club is stronger. Only the measured *directional quality difference*
    # may modestly increase confidence in the pre-match goal-difference signal.
    # This prevents lineup confirmation from weakening a verified tier/Elo
    # prior when the actual player-quality evidence is neutral or unavailable.
    lineup_evidence = 0.0
    if home_lineup_known and away_lineup_known:
        home_lineup_factor = float(context_result.get("home_lineup_factor") or 1.0)
        away_lineup_factor = float(context_result.get("away_lineup_factor") or 1.0)
        lineup_direction_strength = abs(math.log(
            clamp(home_lineup_factor, 0.90, 1.10)
            / clamp(away_lineup_factor, 0.90, 1.10)
        ))
        lineup_evidence = min(0.25, 1.25 * lineup_direction_strength)
    injury_result = context_result.get("injury_context") or {}
    injury_evidence = 0.45 if injury_result.get("applied") else 0.0
    base_goal_diff_confidence = max(
        paired_form_evidence,
        paired_local_rating_evidence,
        min(0.65, max(0.0, float(h2h_reliability or 0.0))),
        lineup_evidence,
        injury_evidence,
    )
    elo_result = apply_global_elo_lambda_adjustment(
        lambda_home=lam_h,
        lambda_away=lam_a,
        home_team=home_team,
        away_team=away_team,
        elo_data=(ratings_map or {}).get("_global_elo") or {},
        local_ratings=ratings_map or {},
        target_date=(match_context or {}).get("match_date"),
        current_league_overrides=current_league_overrides,
        base_goal_diff_confidence=base_goal_diff_confidence,
    )
    matchup_context["global_elo_base_goal_diff_confidence"] = round(
        base_goal_diff_confidence, 4
    )
    matchup_context["global_elo_base_evidence_sources"] = {
        "paired_recent_form": round(paired_form_evidence, 4),
        "paired_local_ratings": round(paired_local_rating_evidence, 4),
        "head_to_head": round(min(0.65, max(0.0, float(h2h_reliability or 0.0))), 4),
        "verified_lineups": round(lineup_evidence, 4),
        "profile_backed_injuries": round(injury_evidence, 4),
    }
    lam_h = float(elo_result["lambda_home"])
    lam_a = float(elo_result["lambda_away"])
    matchup_context["global_elo"] = elo_result["diagnostics"]
    matchup_context["matchup_lambda_home_before_ml"] = round(lam_h, 4)
    matchup_context["matchup_lambda_away_before_ml"] = round(lam_a, 4)

    # ML is a separate residual layer and remains bounded.
    ml_base_h, ml_base_a = lam_h, lam_a
    ml_model = (ratings_map or {}).get("_ml_model") or {}
    if ratings_map is not None and match_id:
        ratings_map.setdefault("_ml_base_lambda_by_match", {})[str(match_id)] = [ml_base_h, ml_base_a]
    lam_h, lam_a, ml_diagnostics = apply_residual_model(
        ml_model, lam_h, lam_a, league=league_cn or league_slug, context=matchup_context
    )
    matchup_context["prematch_lambda_home_final"] = round(lam_h, 4)
    matchup_context["prematch_lambda_away_final"] = round(lam_a, 4)
    matchup_context["ml_lambda_delta_home"] = round(lam_h - ml_base_h, 4)
    matchup_context["ml_lambda_delta_away"] = round(lam_a - ml_base_a, 4)
    matchup_context["ml_model_enabled"] = bool(ml_diagnostics.get("applied")) if isinstance(ml_diagnostics, dict) else False
    matchup_context["ml_model_diagnostics"] = ml_diagnostics if isinstance(ml_diagnostics, dict) else {}
    if ratings_map is not None and match_id:
        ratings_map.setdefault("_matchup_context_by_match", {})[str(match_id)] = matchup_context

    return round(clamp(lam_h, 0.25, 5.20), 3), round(clamp(lam_a, 0.20, 4.80), 3)


async def load_global_elo_ratings(
    client: httpx.AsyncClient,
    *,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Load historical results on cold start or during the explicit nightly refresh.

    During the active day, retain the last known-good Elo prior in memory.
    The midnight refresh picks up the previous day's results without making a
    full historical replay a side effect of ordinary live polling.
    """
    global _GLOBAL_ELO_CACHE, _GLOBAL_ELO_CACHE_AT, _GLOBAL_ELO_CACHE_RETRY_AT, _GLOBAL_ELO_DIRTY_AT

    def refresh_due(now: datetime) -> bool:
        if _GLOBAL_ELO_CACHE_RETRY_AT is not None and now < _GLOBAL_ELO_CACHE_RETRY_AT:
            return False
        return bool(force_refresh) or global_elo_cache_needs_refresh(
            now_utc=now,
            cache_at=_GLOBAL_ELO_CACHE_AT,
            dirty_at=_GLOBAL_ELO_DIRTY_AT,
            retry_at=_GLOBAL_ELO_CACHE_RETRY_AT,
            ttl=_GLOBAL_ELO_CACHE_TTL,
            debounce=_GLOBAL_ELO_REFRESH_DEBOUNCE,
        )

    now_utc = datetime.now(timezone.utc)
    if not refresh_due(now_utc):
        return _GLOBAL_ELO_CACHE or {}

    async with _GLOBAL_ELO_CACHE_LOCK:
        now_utc = datetime.now(timezone.utc)
        if not refresh_due(now_utc):
            return _GLOBAL_ELO_CACHE or {}

        if not SUPABASE_URL.startswith("http"):
            return _GLOBAL_ELO_CACHE or {}

        page_size = 1000
        max_rows = 25000
        matches_url = f"{SUPABASE_URL}/rest/v1/matches"
        external_url = f"{SUPABASE_URL}/rest/v1/dfis_elo_external_results"
        history_url = f"{SUPABASE_URL}/rest/v1/matches_history"
        teams_url = f"{SUPABASE_URL}/rest/v1/teams"
        competitions_url = f"{SUPABASE_URL}/rest/v1/competitions"

        def match_params(offset: int) -> Dict[str, str]:
            return {
                "select": (
                    "kickoff_at,home_score,away_score,home_team_id,away_team_id,competition_id"
                ),
                "status": "eq.finished",
                "home_score": "not.is.null",
                "away_score": "not.is.null",
                "order": "kickoff_at.asc,match_id.asc",
                "limit": str(page_size),
                "offset": str(offset),
            }

        def external_params(offset: int) -> Dict[str, str]:
            # OpenFootball supplies calendar dates, not reliable kick-off times.
            # Only load completed UTC dates; merge_external_elo_results applies
            # an end-of-day timestamp to avoid same-day look-ahead leakage.
            return {
                "select": (
                    "kickoff_at,home_team,away_team,home_score,away_score,"
                    "competition,competition_type,season,source_key"
                ),
                "kickoff_at": f"lt.{now_utc.date().isoformat()}T00:00:00+00:00",
                "order": "kickoff_at.asc,source_key.asc",
                "limit": str(page_size),
                "offset": str(offset),
            }

        def history_params(offset: int) -> Dict[str, str]:
            # matches_history may receive a final score before the normalized
            # matches row is synchronized. Load only completed prior UTC dates.
            return {
                "select": "match_date,league,home_team,away_team,home_score,away_score,status,match_id",
                "status": "eq.FINISHED",
                "home_score": "not.is.null",
                "away_score": "not.is.null",
                # Only FINISHED rows with final scores are included, so today's
                # completed fixtures are safe to absorb immediately. Excluding
                # the whole current UTC date delayed every same-day Elo update.
                "match_date": f"lt.{now_utc.isoformat()}",
                "order": "match_date.asc,match_id.asc",
                "limit": str(page_size),
                "offset": str(offset),
            }

        try:
            first_resp, external_first_resp, history_first_resp, teams_resp, competitions_resp, aliases_resp = await asyncio.gather(
                client.get(
                    matches_url,
                    params=match_params(0),
                    headers=supa_headers(),
                ),
                client.get(
                    external_url,
                    params=external_params(0),
                    headers=supa_headers(),
                ),
                client.get(
                    history_url,
                    params=history_params(0),
                    headers=supa_headers(),
                ),
                client.get(
                    teams_url,
                    params={"select": "team_id,canonical_name", "limit": "1000"},
                    headers=supa_headers(),
                ),
                client.get(
                    competitions_url,
                    params={
                        "select": "competition_id,canonical_name,competition_type,season",
                        "limit": "100",
                    },
                    headers=supa_headers(),
                ),
                client.get(
                    f"{SUPABASE_URL}/rest/v1/team_aliases",
                    params={"select": "team_id,alias,normalized_alias", "limit": "2000"},
                    headers=supa_headers(),
                ),
            )
            first_resp.raise_for_status()
            external_first_resp.raise_for_status()
            teams_resp.raise_for_status()
            competitions_resp.raise_for_status()
            aliases_resp.raise_for_status()

            match_rows = first_resp.json()
            external_rows = external_first_resp.json()
            history_source_available = history_first_resp.status_code == 200
            history_rows = (
                history_first_resp.json()
                if history_source_available else []
            )
            if not isinstance(history_rows, list):
                history_rows = []
                history_source_available = False
            team_rows = teams_resp.json()
            competition_rows = competitions_resp.json()
            alias_rows = aliases_resp.json()
            if (
                not isinstance(match_rows, list)
                or not isinstance(external_rows, list)
                or not isinstance(team_rows, list)
                or not isinstance(competition_rows, list)
                or not isinstance(alias_rows, list)
            ):
                raise ValueError("Normalized Elo source returned a non-list response")

            # Parsed JSON lists own the row objects now. Release the HTTP
            # response bodies before accumulating additional historical pages.
            del first_resp, external_first_resp, history_first_resp
            del teams_resp, competitions_resp, aliases_resp

            # Load both historical sources in bounded batches. This happens only
            # on a cold/expired Elo cache, never on every match calculation.
            # Keep only the accumulated row lists after each response batch is parsed.
            page_responses = []
            external_page_responses = []
            history_page_responses = []
            response = None
            batch = None
            offset = page_size
            while len(match_rows) >= page_size and offset < max_rows:
                offsets = [offset, offset + page_size, offset + 2 * page_size]
                page_responses = await asyncio.gather(*[
                    client.get(
                        matches_url,
                        params=match_params(page_offset),
                        headers=supa_headers(),
                    )
                    for page_offset in offsets
                ])
                stop_after_batch = False
                for response in page_responses:
                    response.raise_for_status()
                    batch = response.json()
                    if not isinstance(batch, list):
                        raise ValueError("Normalized Elo page returned a non-list response")
                    match_rows.extend(batch)
                    if len(batch) < page_size:
                        stop_after_batch = True
                offset += 3 * page_size
                if stop_after_batch:
                    break

            external_offset = page_size
            while len(external_rows) >= page_size and external_offset < max_rows:
                offsets = [external_offset, external_offset + page_size, external_offset + 2 * page_size]
                external_page_responses = await asyncio.gather(*[
                    client.get(
                        external_url,
                        params=external_params(page_offset),
                        headers=supa_headers(),
                    )
                    for page_offset in offsets
                ])
                stop_after_batch = False
                for response in external_page_responses:
                    response.raise_for_status()
                    batch = response.json()
                    if not isinstance(batch, list):
                        raise ValueError("External Elo page returned a non-list response")
                    external_rows.extend(batch)
                    if len(batch) < page_size:
                        stop_after_batch = True
                external_offset += 3 * page_size
                if stop_after_batch:
                    break

            history_source_error = None
            if history_source_available:
                history_offset = page_size
                while len(history_rows) >= page_size and history_offset < max_rows:
                    history_offsets = [
                        history_offset,
                        history_offset + page_size,
                        history_offset + 2 * page_size,
                    ]
                    history_page_responses = await asyncio.gather(*[
                        client.get(
                            history_url,
                            params=history_params(page_offset),
                            headers=supa_headers(),
                        )
                        for page_offset in history_offsets
                    ])
                    stop_after_batch = False
                    for response in history_page_responses:
                        if response.status_code != 200:
                            history_source_error = f"http_{response.status_code}"
                            stop_after_batch = True
                            break
                        batch = response.json()
                        if not isinstance(batch, list):
                            history_source_error = "non_list_response"
                            stop_after_batch = True
                            break
                        history_rows.extend(batch)
                        if len(batch) < page_size:
                            stop_after_batch = True
                    history_offset += 3 * page_size
                    if stop_after_batch:
                        break

            # These responses retain raw JSON byte buffers even after their
            # decoded rows have been appended. Release the final page batches.
            del page_responses, external_page_responses, history_page_responses
            del response, batch

            identity_alias_map = build_team_alias_map(team_rows, alias_rows)
            team_names = {
                str(row.get("team_id") or ""): canonical_team_name(
                    row.get("canonical_name"), identity_alias_map
                )
                for row in team_rows
                if row.get("team_id") and row.get("canonical_name")
            }
            competitions = {
                str(row.get("competition_id") or ""): row
                for row in competition_rows
                if row.get("competition_id")
            }

            # Resolve source variants to existing canonical club names first.
            # Unknown external names remain as supplied and are never fabricated.
            alias_map: Dict[str, str] = {
                normalize_team_key(alias): normalize_team_key(canonical)
                for alias, canonical in identity_alias_map.items()
                if normalize_team_key(alias) and normalize_team_key(canonical)
            }
            for alias_row in alias_rows:
                canonical_name = team_names.get(str(alias_row.get("team_id") or ""), "")
                if not canonical_name:
                    continue
                canonical_key = normalize_team_key(canonical_name)
                for alias_value in (
                    alias_row.get("alias"),
                    alias_row.get("normalized_alias"),
                ):
                    alias_key = normalize_team_key(alias_value)
                    if alias_key and alias_key != canonical_key:
                        alias_map[alias_key] = canonical_key

            elo_rows: List[Dict[str, Any]] = []
            for row in match_rows[:max_rows]:
                home = team_names.get(str(row.get("home_team_id") or ""), "")
                away = team_names.get(str(row.get("away_team_id") or ""), "")
                competition = competitions.get(str(row.get("competition_id") or ""), {})
                if not home or not away or not competition:
                    continue
                elo_rows.append({
                    "kickoff_at": row.get("kickoff_at"),
                    "home_team": home,
                    "away_team": away,
                    "home_score": row.get("home_score"),
                    "away_score": row.get("away_score"),
                    "league": competition.get("canonical_name") or "",
                    "competition_type": competition.get("competition_type") or "",
                    "season": competition.get("season") or "",
                })

            # Keep the canonical registry names as zero-match Elo seeds.
            # A newly registered club must exist in the rating universe before
            # its first completed result is available.
            registered_team_names = [
                str(row.get("canonical_name") or "").strip()
                for row in team_rows
                if str(row.get("canonical_name") or "").strip()
            ]

            # The normalized Elo rows contain everything needed from the
            # canonical matches source; discard its wider raw records now.
            # Keep team_rows and competition_rows alive until AI strength candidates are reconciled.
            del match_rows, alias_rows, competitions

            history_elo_rows = normalize_history_elo_results(history_rows[:max_rows])
            del history_rows
            elo_rows, history_merge_stats = merge_external_elo_results(
                match_rows=elo_rows,
                external_rows=history_elo_rows,
                aliases=alias_map,
                canonical_names=team_names.values(),
                as_of=now_utc,
            )
            del history_elo_rows

            elo_rows, external_merge_stats = merge_external_elo_results(
                match_rows=elo_rows,
                external_rows=external_rows[:max_rows],
                aliases=alias_map,
                canonical_names=team_names.values(),
                as_of=now_utc,
            )
            del external_rows, team_names

            # Build the historical Elo snapshot while retaining the canonical
            # team and competition registries needed to reconcile external AI
            # strength estimates. Releasing these inputs before this call raised
            # UnboundLocalError and silently returned an empty Global Elo prior.
            built = build_global_elo_ratings(
                elo_rows,
                aliases=identity_alias_map,
                registered_teams=registered_team_names,
            )
            built["aliases"] = alias_map
            built["history_merge"] = history_merge_stats
            built["history_source_available"] = history_source_available
            built["history_source_error"] = history_source_error
            built["external_merge"] = external_merge_stats
            built["ai_team_strength_estimates"] = await _refresh_ai_team_strength_estimates(
                client, built, team_rows, competition_rows
            )
            # All dependent reconciliation is complete; now release replay inputs.
            del elo_rows, registered_team_names, team_rows, competition_rows
            if int(built.get("matches_used") or 0) > 0:
                _GLOBAL_ELO_CACHE = built
                _GLOBAL_ELO_CACHE_AT = datetime.now(timezone.utc)
                _GLOBAL_ELO_CACHE_RETRY_AT = None
                _GLOBAL_ELO_DIRTY_AT = None
                print("DFIS_GLOBAL_ELO_READY", {
                    "matches": built.get("matches_used"),
                    "teams": built.get("rated_teams"),
                    "teams_with_match_history": built.get("teams_with_match_history"),
                    "match_snapshots_cached": len(built.get("match_snapshots") or {}),
                    "registered_teams_seeded": built.get("registered_teams_seeded"),
                    "cross_league_matches": built.get("cross_league_matches"),
                    "history_merge": built.get("history_merge") or {},
                    "history_source_available": built.get("history_source_available"),
                    "history_source_error": built.get("history_source_error"),
                    "external_merge": built.get("external_merge") or {},
                }, flush=True)
            return _GLOBAL_ELO_CACHE or built

        except Exception as exc:
            # Keep the last known-good ratings and apply a short retry backoff.
            # This protects Supabase and prediction latency during a transient
            # source/API failure without dropping the Elo contribution.
            _GLOBAL_ELO_CACHE_RETRY_AT = datetime.now(timezone.utc) + _GLOBAL_ELO_CACHE_RETRY_DELAY
            print("DFIS_GLOBAL_ELO_UNAVAILABLE", type(exc).__name__, flush=True)
            return _GLOBAL_ELO_CACHE or {}


async def _load_existing_data_uncached(
    client: httpx.AsyncClient,
    *,
    refresh_elo: bool = False,
) -> Tuple[Dict[str, dict], Dict[str, List[dict]], Dict[str, dict]]:
    # Fetch compact/control tables together. The three largest JSON datasets
    # (snapshots, learning ledger, feature archive) are fetched and decoded one
    # at a time so their raw HTTP bodies never coexist in memory.
    m_res, r_res, f_res, c_res, epoch_res, teams_res, aliases_res = await asyncio.gather(
        client.get(
            f"{SUPABASE_URL}/rest/v1/matches_history?select=*&order=match_date.desc&limit=300",
            headers=supa_headers(),
        ),
        client.get(
            f"{SUPABASE_URL}/rest/v1/team_ratings?select=*&limit=1000",
            headers=supa_headers(),
        ),
        client.get(
            f"{SUPABASE_URL}/rest/v1/team_feature_profiles?select=*&limit=1000",
            headers=supa_headers(),
        ),
        client.get(
            f"{SUPABASE_URL}/rest/v1/scoreline_calibration_profiles?select=*&limit=100",
            headers=supa_headers(),
        ),
        client.get(
            f"{SUPABASE_URL}/rest/v1/dfis_learning_control?select=*&singleton=eq.true&limit=1",
            headers=supa_headers(),
        ),
        client.get(
            f"{SUPABASE_URL}/rest/v1/teams?select=team_id,canonical_name&limit=1000",
            headers=supa_headers(),
        ),
        client.get(
            f"{SUPABASE_URL}/rest/v1/team_aliases?select=team_id,alias,normalized_alias&limit=2000",
            headers=supa_headers(),
        ),
    )

    team_rows = teams_res.json() if teams_res.status_code == 200 else []
    alias_rows = aliases_res.json() if aliases_res.status_code == 200 else []
    team_aliases = build_team_alias_map(
        team_rows if isinstance(team_rows, list) else [],
        alias_rows if isinstance(alias_rows, list) else [],
    )

    matches_map: Dict[str, dict] = {}
    if m_res.status_code == 200:
        match_rows = m_res.json()
        for row in match_rows:
            matches_map[row["match_id"]] = row
        del match_rows
    del m_res

    ratings_map: Dict[str, dict] = {}
    if r_res.status_code == 200:
        rating_rows = r_res.json()
        ratings_map.update(merge_team_rating_rows(rating_rows, team_aliases))
        del rating_rows
    del r_res
    ratings_map["_team_aliases"] = team_aliases

    feature_profiles: Dict[str, Dict[str, Any]] = {}
    if f_res.status_code == 200:
        feature_profile_rows = f_res.json()
        for row in feature_profile_rows:
            raw_team = str(row.get("team_name") or "").strip()
            team = canonical_team_name(raw_team, team_aliases)
            if team:
                incoming = {
                    "matches": int(row.get("matches_count") or 0),
                    "accuracy_n": int(row.get("accuracy_count") or 0),
                    "avg_shots": row.get("avg_shots"),
                    "avg_sot": row.get("avg_sot"),
                    "avg_shot_accuracy": row.get("avg_shot_accuracy"),
                    "avg_goals": row.get("avg_goals"),
                    "avg_conceded": row.get("avg_conceded"),
                    "avg_possession": row.get("avg_possession"),
                    "avg_corners": row.get("avg_corners"),
                }
                previous = feature_profiles.get(team)
                if previous is None:
                    feature_profiles[team] = incoming
                else:
                    old_n = max(0, int(previous.get("matches") or 0))
                    new_n = max(0, int(incoming.get("matches") or 0))
                    total_n = old_n + new_n
                    for metric in ("avg_shots", "avg_sot", "avg_shot_accuracy", "avg_goals",
                                   "avg_conceded", "avg_possession", "avg_corners"):
                        old_value, new_value = previous.get(metric), incoming.get(metric)
                        if old_value is None:
                            previous[metric] = new_value
                        elif new_value is not None and total_n:
                            previous[metric] = (
                                float(old_value) * old_n + float(new_value) * new_n
                            ) / total_n
                    previous["matches"] = total_n
                    previous["accuracy_n"] = int(previous.get("accuracy_n") or 0) + int(incoming.get("accuracy_n") or 0)
        del feature_profile_rows
    del f_res
    ratings_map["_feature_profiles"] = feature_profiles

    calibration_profiles: Dict[str, Dict[str, Any]] = {}
    if c_res.status_code == 200:
        calibration_rows = c_res.json()
        for row in calibration_rows:
            league_key = str(row.get("league_key") or "__GLOBAL__")
            profile = {
                "sample_count": int(row.get("sample_count") or 0),
                "phi_home": row.get("phi_home"),
                "phi_away": row.get("phi_away"),
            }
            calibration_profiles[league_key] = profile
            mapped_slug = LEAGUE_CN_TO_SLUG.get(league_key)
            if mapped_slug:
                calibration_profiles[mapped_slug] = profile
        del calibration_rows
    del c_res
    ratings_map["_scoreline_calibration"] = calibration_profiles

    # Load full snapshot histories only for unfinished or not-yet-learned
    # matches. A global sort over thousands of JSONB score matrices can exceed
    # the Supabase statement timeout even when each HTTP response is paged.
    snaps_map: Dict[str, List[dict]] = {}
    unfinished_match_ids: List[str] = []
    learned_finished_match_ids: List[str] = []
    for match_id, match_row in matches_map.items():
        status = str(match_row.get("status") or "").upper()
        learned = bool(match_row.get("is_learned"))
        if status == "FINISHED" and learned:
            learned_finished_match_ids.append(str(match_id))
        else:
            unfinished_match_ids.append(str(match_id))

    snapshot_chunk_size = 20
    snapshot_chunks_loaded = 0
    snapshot_rows_loaded = 0
    for chunk_start in range(0, len(unfinished_match_ids), snapshot_chunk_size):
        match_id_chunk = unfinished_match_ids[chunk_start:chunk_start + snapshot_chunk_size]
        s_res = await client.get(
            f"{SUPABASE_URL}/rest/v1/prediction_snapshots",
            params={
                "select": "match_id,created_at,stage_label,minute,prob_home,prob_draw,prob_away,top_scores",
                "match_id": f"in.({','.join(match_id_chunk)})",
                "order": "match_id.asc,created_at.asc",
                "limit": "1000",
            },
            headers=supa_headers(),
        )
        if s_res.status_code != 200:
            status = s_res.status_code
            detail = s_res.text[:240]
            del s_res
            raise RuntimeError(
                f"prediction snapshot match batch read failed at offset "
                f"{chunk_start}: HTTP {status} {detail}"
            )
        snapshot_rows = s_res.json()
        del s_res
        if not isinstance(snapshot_rows, list):
            raise RuntimeError(
                f"prediction snapshot match batch returned a non-list at offset {chunk_start}"
            )
        for row in snapshot_rows:
            match_key = str(row.get("match_id") or "")
            if match_key:
                snaps_map.setdefault(match_key, []).append(row)
        snapshot_rows_loaded += len(snapshot_rows)
        snapshot_chunks_loaded += 1
        del snapshot_rows

    # Learned finished matches are used only as recent-form context. Fetch one
    # latest indexed metadata record per team rather than replaying every old
    # probability matrix. This preserves final red-card/rotation evidence.
    meta_chunks_loaded = 0
    for chunk_start in range(0, len(learned_finished_match_ids), 50):
        match_id_chunk = learned_finished_match_ids[chunk_start:chunk_start + 50]
        meta_res = await client.post(
            f"{SUPABASE_URL}/rest/v1/rpc/dfis_latest_snapshot_meta_index",
            headers=supa_headers(),
            json={"p_match_ids": match_id_chunk},
        )
        if meta_res.status_code != 200:
            print("DFIS_FINISHED_SNAPSHOT_META_UNAVAILABLE", {
                "offset": chunk_start,
                "status": meta_res.status_code,
                "detail": meta_res.text[:240],
            }, flush=True)
            del meta_res
            continue
        meta_rows = meta_res.json()
        del meta_res
        if isinstance(meta_rows, list):
            for row in meta_rows:
                match_key = str(row.get("match_id") or "")
                if not match_key:
                    continue
                meta = row.get("top_scores_meta")
                snaps_map.setdefault(match_key, []).append({
                    "match_id": match_key,
                    "created_at": row.get("created_at"),
                    "stage_label": row.get("stage_label"),
                    "minute": row.get("minute"),
                    "prob_home": row.get("prob_home"),
                    "prob_draw": row.get("prob_draw"),
                    "prob_away": row.get("prob_away"),
                    "top_scores": {"_dfis_meta": meta if isinstance(meta, dict) else {}},
                })
            meta_chunks_loaded += 1
        del meta_rows

    for match_snapshots in snaps_map.values():
        match_snapshots.sort(key=lambda row: str(row.get("created_at") or ""))
    print("DFIS_SNAPSHOT_LOAD_COMPLETE", {
        "unfinished_matches": len(unfinished_match_ids),
        "learned_finished_matches": len(learned_finished_match_ids),
        "match_chunks": snapshot_chunks_loaded,
        "meta_chunks": meta_chunks_loaded,
        "full_snapshot_rows": snapshot_rows_loaded,
        "indexed_meta_rows": sum(1 for mid in learned_finished_match_ids if snaps_map.get(mid)),
        "matches": len(snaps_map),
    }, flush=True)

    # Restore the latest per-team process profile from the compact learning ledger.
    ledger_res = await client.get(
        f"{SUPABASE_URL}/rest/v1/match_learning_ledger?select=home_team,away_team,home_rating_after,away_rating_after,learned_at&order=learned_at.desc&limit=5000",
        headers=supa_headers(),
    )
    if ledger_res.status_code == 200:
        ledger_rows = ledger_res.json()
        del ledger_res
        seen_profiles = set()
        for ledger_row in ledger_rows:
            for team_key, rating_key in (("home_team", "home_rating_after"), ("away_team", "away_rating_after")):
                raw_team_name = str(ledger_row.get(team_key) or "").strip()
                team_name = canonical_team_name(raw_team_name, team_aliases)
                rating_data = ledger_row.get(rating_key) or {}
                profile = rating_data.get("process_profile") if isinstance(rating_data, dict) else None
                if team_name and team_name not in seen_profiles and isinstance(profile, dict):
                    if team_name in ratings_map:
                        ratings_map[team_name]["process_profile"] = profile
                    seen_profiles.add(team_name)
        del ledger_rows
    else:
        del ledger_res

    # Build/refresh Elo before decoding the large JSONB feature archive. This
    # prevents historical replay temporaries from overlapping the 5,000-row archive.
    ratings_map["_global_elo"] = (
        await load_global_elo_ratings(client, force_refresh=True)
        if refresh_elo else await load_global_elo_ratings(client)
    )

    # This complete rolling feature archive is used by opponent-aware matchup
    # context as well as ML training; keep the same 5,000-row coverage.
    archive_res = await client.get(
        f"{SUPABASE_URL}/rest/v1/match_feature_archive?select=match_id,match_date,league,home_team,away_team,feature_data&order=match_date.desc&limit=5000",
        headers=supa_headers(),
    )
    archive_rows = archive_res.json() if archive_res.status_code == 200 else []
    del archive_res
    ratings_map["_match_feature_archive"] = archive_rows

    # Rating continuation and ML training have independent time windows.
    control_rows = epoch_res.json() if epoch_res.status_code == 200 else []
    del epoch_res
    control_row = control_rows[0] if control_rows else {}
    del control_rows
    rating_learning_started_at = (
        control_row.get("rating_learning_started_at")
        or control_row.get("learning_started_at")
    )
    ml_training_started_at = control_row.get("ml_training_started_at")
    ratings_map["_rating_learning_started_at"] = rating_learning_started_at
    ratings_map["_ml_training_started_at"] = ml_training_started_at
    # Backward-compatible aliases for status/older call sites.
    ratings_map["_learning_started_at"] = rating_learning_started_at
    ratings_map["_learning_epoch_configured"] = bool(rating_learning_started_at)

    if ml_training_started_at:
        try:
            training_start = _parse_iso_utc(str(ml_training_started_at))
            archived_training_rows = []
            if training_start is not None:
                for row in archive_rows:
                    row_date = _parse_iso_utc(str(row.get("match_date") or ""))
                    if row_date is not None and row_date >= training_start:
                        archived_training_rows.append(row)
            ml_model, probability_calibrator, cache_hit = train_models_cached(
                archived_training_rows,
                training_started_at=str(ml_training_started_at),
            )
            ratings_map["_ml_model"] = ml_model
            ratings_map["_probability_calibrator"] = probability_calibrator
            ratings_map["_ml_training_cache_hit"] = cache_hit
            del archived_training_rows
        except Exception as exc:
            ratings_map["_ml_model"] = {
                "enabled": False, "reason": f"training_data_unavailable:{type(exc).__name__}"
            }
    else:
        ratings_map["_ml_model"] = {
            "enabled": False,
            "reason": "ml_training_window_not_configured" if control_row else "learning_control_not_configured",
        }

    return matches_map, snaps_map, ratings_map


def _should_run_nightly_maintenance(
    now_utc: datetime,
    *,
    scoreboard_complete: bool,
    has_live_matches: bool,
    attempted_local_date: Optional[str],
) -> bool:
    """Run the full historical refresh at most once during the Rome 00:00-02:59 window.

    Never infer that there are no live matches when one or more scoreboard
    sources failed; the nightly task requires a complete scoreboard scan.
    """
    if not scoreboard_complete or has_live_matches:
        return False
    current = now_utc
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    local_now = current.astimezone(_GLOBAL_ELO_TIMEZONE)
    return 0 <= local_now.hour < 3 and attempted_local_date != local_now.date().isoformat()


async def fetch_existing_data(
    client: httpx.AsyncClient,
    *,
    use_cache: bool = False,
    force_refresh: bool = False,
    refresh_elo: bool = False,
) -> Tuple[Dict[str, dict], Dict[str, List[dict]], Dict[str, dict]]:
    """Load the complete working set, normally reusing its daily mutable cache.

    Per-match predictions, snapshots, learned ratings and feature archives are
    written through to the shared cache. Full historical reads are reserved for
    cold start, the explicit nightly refresh, or the safety TTL expiry.
    """
    global _DFIS_LIVE_DATA_CACHE, _DFIS_LIVE_DATA_CACHE_AT
    if not use_cache:
        if refresh_elo:
            return await _load_existing_data_uncached(client, refresh_elo=True)
        return await _load_existing_data_uncached(client)

    now_utc = datetime.now(timezone.utc)
    if (
        not force_refresh
        and _DFIS_LIVE_DATA_CACHE is not None
        and _DFIS_LIVE_DATA_CACHE_AT is not None
        and now_utc - _DFIS_LIVE_DATA_CACHE_AT < _DFIS_LIVE_DATA_CACHE_TTL
    ):
        return _DFIS_LIVE_DATA_CACHE

    async with _DFIS_LIVE_DATA_CACHE_LOCK:
        now_utc = datetime.now(timezone.utc)
        if (
            not force_refresh
            and _DFIS_LIVE_DATA_CACHE is not None
            and _DFIS_LIVE_DATA_CACHE_AT is not None
            and now_utc - _DFIS_LIVE_DATA_CACHE_AT < _DFIS_LIVE_DATA_CACHE_TTL
        ):
            return _DFIS_LIVE_DATA_CACHE

        # Release the expired working set, including its full JSONB archive,
        # before decoding the replacement. Avoid old/new cache overlap at peak.
        _DFIS_LIVE_DATA_CACHE = None
        _DFIS_LIVE_DATA_CACHE_AT = None
        gc.collect()
        loaded = (
            await _load_existing_data_uncached(client, refresh_elo=True)
            if refresh_elo else await _load_existing_data_uncached(client)
        )
        _DFIS_LIVE_DATA_CACHE = loaded
        _DFIS_LIVE_DATA_CACHE_AT = datetime.now(timezone.utc)
        print(
            "DFIS_LIVE_DATA_CACHE",
            {"status": "miss_loaded_full_dataset", "matches": len(loaded[0]),
             "snapshots_matches": len(loaded[1]),
             "snapshots_total": sum(len(rows) for rows in loaded[1].values()),
             "ratings": max(0, len(loaded[2]) - 2),
             "ttl_seconds": int(_DFIS_LIVE_DATA_CACHE_TTL.total_seconds())},
            flush=True,
        )
        return loaded


def update_cached_match_rows(rows: List[Dict[str, Any]]) -> None:
    """Write through scheduler-only match/status changes into the cached dataset."""
    if not rows or _DFIS_LIVE_DATA_CACHE is None:
        return
    matches_map = _DFIS_LIVE_DATA_CACHE[0]
    for row in rows:
        match_id = str(row.get("match_id") or "")
        if not match_id:
            continue
        current = matches_map.get(match_id)
        if current is None:
            matches_map[match_id] = dict(row)
        else:
            current.update(row)


async def execute_single_match_update(
    client: httpx.AsyncClient,
    now_utc: datetime,
    league_slug: str,
    league_cn: str,
    ev: Dict[str, Any],
    existing_matches: Dict[str, dict],
    existing_snaps: Dict[str, List[dict]],
    is_manual_force: bool = False,
    override_mode: Optional[str] = None,
    prefetched_summary: Optional[Dict[str, Any]] = None,
    target_db_match_id: Optional[str] = None,
    ratings_map: Optional[Dict[str, dict]] = None,
    force_lineup_poll: bool = False,
    force_prematch_refresh: bool = False,
) -> Optional[Dict[str, Any]]:
    raw_id = str(ev.get("id") or "")
    match_id = target_db_match_id or (raw_id if raw_id.startswith("espn_") else f"espn_{raw_id}")
    clean_espn_id = raw_id.replace("espn_", "").strip()

    comps = ev.get("competitions") or []
    if not comps:
        return None
    comp = comps[0]
    venue_payload = comp.get("venue") or {}
    venue_payload = venue_payload if isinstance(venue_payload, dict) else {}
    neutral_site = bool(
        comp.get("neutralSite") is True
        or ev.get("neutralSite") is True
        or venue_payload.get("neutralSite") is True
    )
    venue_name = str(
        venue_payload.get("fullName")
        or venue_payload.get("displayName")
        or venue_payload.get("name")
        or ""
    ).strip()
    if neutral_site:
        print("[DFIS_NEUTRAL_SITE]", {
            "match_id": str(ev.get("id") or ""),
            "venue": venue_name,
        }, flush=True)
    round_label = extract_cup_round_label(ev, league_slug)
    if not round_label and isinstance(prefetched_summary, dict):
        round_label = extract_cup_round_label(prefetched_summary.get("header") or {}, league_slug)
    competitors = comp.get("competitors") or []
    if len(competitors) < 2:
        return None

    home_comp = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
    away_comp = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])

    home_team = (home_comp.get("team") or {}).get("displayName") or "主队"
    away_team = (away_comp.get("team") or {}).get("displayName") or "客队"
    home_team_id = str((home_comp.get("team") or {}).get("id") or "")
    away_team_id = str((away_comp.get("team") or {}).get("id") or "")
    venue_advantage_side = resolve_venue_advantage_side(
        venue_name, home_team, away_team, neutral_site=neutral_site,
    )
    if venue_advantage_side != "home":
        print("[DFIS_VENUE_ADVANTAGE_SIDE]", {
            "match_id": str(ev.get("id") or ""),
            "home_team": home_team,
            "away_team": away_team,
            "venue": venue_name,
            "neutral_site": neutral_site,
            "venue_advantage_side": venue_advantage_side,
        }, flush=True)

    try:
        home_score = int(home_comp.get("score") or 0)
        away_score = int(away_comp.get("score") or 0)
    except ValueError:
        home_score, away_score = 0, 0
    score_breakdown = extract_match_score_breakdown(home_comp, away_comp, ev.get("status") or comp.get("status") or {})
    # ESPN's aggregate score can include the shootout tally (e.g. 9-8)
    # after a 4-2 match. Persist regulation + extra-time goals as the match score.
    if score_breakdown.get("regulation_score_known"):
        home_score = int(score_breakdown["regulation_home_score"] or 0) + int(score_breakdown["extra_time_home_score"] or 0)
        away_score = int(score_breakdown["regulation_away_score"] or 0) + int(score_breakdown["extra_time_away_score"] or 0)

    # Merge both ESPN status levels. Either level may update before the other:
    # FINISHED wins over stale IN, and IN wins over stale PRE.
    event_status = ev.get("status") or {}
    competition_status = comp.get("status") or {}
    status_candidates = [event_status, competition_status]
    state_candidates = [
        (
            str(((candidate.get("type") or {}).get("state")) or "").lower(),
            str(((candidate.get("type") or {}).get("name")) or "").upper(),
            candidate,
        )
        for candidate in status_candidates
        if candidate
    ]

    finished_candidate = next(
        (item for item in state_candidates if item[0] == "post" or "FINAL" in item[1]),
        None,
    )
    live_candidates = [
        item for item in state_candidates
        if (
            item[0] == "in"
            or (
                item[0] != "post"
                and (
                    espn_match_phase(item[2]) != "REGULAR"
                    or is_halftime_status(item[2])
                )
            )
        )
    ]
    # ESPN 的 event.status 与 competition.status 可能不同步。
    # 不再固定优先取 event.status（列表中的第一个），而是比较两层的比赛时钟，
    # 选择比赛进度更靠后的有效 IN_PLAY 状态，避免旧时钟把 15' 节点拖到 20' 才触发。
    live_candidate = max(
        live_candidates,
        key=lambda item: (
            int(item[2].get("period") or 1),
            int(is_halftime_status(item[2])),
            parse_clock_info(item[2], "IN_PLAY")[0],
        ),
        default=None,
    )
    # Do not let a stale FINAL on one ESPN status layer stop the live poll
    # while the other layer is already reporting second-half stoppage time.
    if finished_candidate and live_candidate:
        finished_obj = finished_candidate[2]
        live_obj = live_candidate[2]
        finished_phase = espn_match_phase(finished_obj)
        live_phase = espn_match_phase(live_obj)
        finished_minute = parse_clock_info(finished_obj, "IN_PLAY")[0]
        live_minute = parse_clock_info(live_obj, "IN_PLAY")[0]
        try:
            finished_period = int(finished_obj.get("period") or 1)
        except (TypeError, ValueError):
            finished_period = 1
        try:
            live_period = int(live_obj.get("period") or 1)
        except (TypeError, ValueError):
            live_period = 1
        # A stale POST/FINAL on one ESPN layer must not terminate extra time
        # reported by the other layer. Compare phase and actual elapsed progress,
        # not only whether the stale FINAL itself says "regular" or "extra time".
        live_phase_is_later = (
            (live_phase in ("EXTRA_TIME_1", "EXTRA_TIME_2") and finished_phase == "REGULAR")
            or (live_phase == "PENALTIES" and finished_phase != "PENALTIES")
            or live_period > finished_period
            or live_minute > finished_minute
        )
        if live_phase_is_later:
            finished_candidate = None
    if finished_candidate:
        state_raw, detail_raw, status_obj = finished_candidate
        norm_status = "FINISHED"
    elif live_candidate:
        state_raw, detail_raw, status_obj = live_candidate
        phase = espn_match_phase(status_obj)
        if phase == "PENALTIES":
            norm_status = "PENALTIES"
        elif phase in ("EXTRA_TIME_1", "EXTRA_TIME_2"):
            norm_status = "EXTRA_TIME"
        else:
            norm_status = "PAUSED" if is_halftime_status(status_obj) else "IN_PLAY"
    else:
        fallback_candidate = state_candidates[0] if state_candidates else ("pre", "", {})
        state_raw, detail_raw, status_obj = fallback_candidate
        norm_status = "SCHEDULED"

    # Mark the eliminated team for every completed single-leg cup knockout,
    # not only penalty shootouts. Two-legged ties and league/group stages are
    # excluded because the match winner may not be the overall qualifier.
    advancement_round = str(round_label or "").strip()
    is_single_leg_knockout = bool(
        league_slug in CUP_COMPETITION_SLUGS
        and advancement_round
        and not any(token in advancement_round for token in ("小组赛", "联赛阶段", "首回合", "次回合"))
    )
    advancing_side = None
    if norm_status == "FINISHED" and is_single_leg_knockout:
        home_won = home_comp.get("winner") is True
        away_won = away_comp.get("winner") is True
        if home_won != away_won:
            advancing_side = "HOME" if home_won else "AWAY"
        elif home_score != away_score:
            # Fallback for providers/fixtures where the explicit winner flag is absent.
            advancing_side = "HOME" if home_score > away_score else "AWAY"

    match_date = ev.get("date") or comp.get("date") or now_utc.isoformat()
    team_lifecycle = await _ensure_espn_team_lifecycle(
        client,
        league_slug,
        home_comp.get("team") or {},
        away_comp.get("team") or {},
        match_date,
        ratings_map=ratings_map,
    )
    home_identity = team_lifecycle.get("home")
    away_identity = team_lifecycle.get("away")
    home_membership = (home_identity or {}).get("membership") or {}
    away_membership = (away_identity or {}).get("membership") or {}
    prev_match = existing_matches.get(match_id)
    if prev_match:
        persisted_status = str(prev_match.get("status") or "").upper()
        if (
            norm_status == "SCHEDULED"
            and persisted_status in ("IN_PLAY", "PAUSED", "EXTRA_TIME", "PENALTIES", "FINISHED")
        ):
            norm_status = persisted_status
        try:
            home_score = max(int(home_score or 0), int(prev_match.get("home_score") or 0))
            away_score = max(int(away_score or 0), int(prev_match.get("away_score") or 0))
        except (TypeError, ValueError):
            pass
    match_snaps = existing_snaps.get(match_id) or []

    last_snap = match_snaps[-1] if match_snaps else None
    prev_meta = get_snap_meta(last_snap)

    auto_snaps = get_auto_snapshots(match_snaps)
    last_auto_snap = auto_snaps[-1] if auto_snaps else None
    last_auto_meta = get_snap_meta(last_auto_snap)

    if not prev_match:
        new_row = {
            "match_id": match_id,
            "league": league_cn,
            "round_label": round_label,
            "home_team": home_team,
            "away_team": away_team,
            "match_date": match_date,
            "status": norm_status,
            "home_score": home_score,
            "away_score": away_score,
            **score_breakdown,
            "advancing_side": advancing_side,
            "ai_home_mod": 1.0,
            "ai_away_mod": 1.0,
            "total_goals_mod": 1.0,
            "is_learned": False,
        }
        await client.post(
            f"{SUPABASE_URL}/rest/v1/matches_history",
            headers=supa_headers(),
            json=new_row,
        )
        prev_match = new_row
        existing_matches[match_id] = prev_match

    need_summary = False
    trigger_reason = ""
    narrative_mode = "LIVE_TICK"
    due_periodic_node = None

    completed_auto_modes = {
        str(get_snap_meta(s).get("narrative_mode") or "")
        for s in auto_snaps
    }

    # 固定周期节点单独记账，不能用“最后一条自动快照”的分钟代替。
    # 进球/红牌/换人等事件快照不应吞掉尚未完成的15分钟节点。
    # 固定比赛分钟节点：15/30/45/60/75。逐个记账，绝不使用15分钟分桶。
    # 若 /tick 漏跑，下一次轮询按顺序补齐尚未完成的节点。
    periodic_nodes = (15, 30, 45, 60, 75)
    completed_periodic_nodes = set()
    for snap in auto_snaps:
        snap_meta = get_snap_meta(snap)
        saved_nodes = snap_meta.get("completed_periodic_nodes") or []
        if isinstance(saved_nodes, list):
            for node in saved_nodes:
                try:
                    node = int(node)
                    if node in periodic_nodes:
                        completed_periodic_nodes.add(node)
                except (TypeError, ValueError):
                    continue
        # 兼容旧版周期快照：根据快照实际比赛分钟还原对应固定节点。
        if "15分钟周期战况更新" in str(snap.get("stage_label") or ""):
            try:
                snap_minute = int(snap.get("minute") or 0)
                legacy_node = (snap_minute // 15) * 15
                if legacy_node in periodic_nodes:
                    completed_periodic_nodes.add(legacy_node)
            except (TypeError, ValueError):
                pass

    # A previously persisted halftime report already represents the 45' checkpoint.
    # This also repairs matches whose halftime snapshot predates the new scheduler.
    if "HALFTIME" in completed_auto_modes:
        completed_periodic_nodes.add(45)

    # 统一计算距离开赛分钟数（时区安全）
    ko_dt = _parse_iso_utc(str(match_date), now_utc + timedelta(hours=24))
    mins_to_ko = (ko_dt - now_utc).total_seconds() / 60.0

    # Prematch cadence is based only on automatic prematch snapshots. Manual force
    # refreshes must never reset the 6-hour clock or masquerade as an automatic cycle.
    prematch_auto_snaps = [
        s for s in auto_snaps
        if int(s.get("minute") or 0) == 0
        and any(k in str(s.get("stage_label") or "") for k in ("赛前", "初盘", "首发", "6小时"))
    ]
    latest_prematch_auto = prematch_auto_snaps[-1] if prematch_auto_snaps else None
    has_initial_prematch = any(
        get_snap_meta(s).get("narrative_mode") == "PREMATCH_INITIAL"
        or "赛前初盘" in str(s.get("stage_label") or "")
        for s in prematch_auto_snaps
    )
    latest_prematch_at = (
        _parse_iso_utc(str((latest_prematch_auto or {}).get("created_at") or ""))
        if latest_prematch_auto else None
    )

    if is_manual_force:
        need_summary = True
    else:
        if norm_status == "SCHEDULED" and force_lineup_poll:
            # Explicit scheduler-selected XI probe must not be hidden by an older
            # PREMATCH_6H/CYCLE dedupe key or stale summary metadata.
            need_summary = True
            trigger_reason = "官方首发与替补深度拆解"
            narrative_mode = "LINEUP"
        elif norm_status == "SCHEDULED" and force_prematch_refresh:
            # A code deploy changes the model but must not wait six hours before
            # replacing today's already-saved forecasts. This remains an ordinary
            # automatic cycle, so it updates last_pred_at and uses cycle dedupe.
            need_summary = True
            trigger_reason = "模型版本更新·赛前预测重新校准"
            narrative_mode = "PREMATCH_CYCLE"
        elif norm_status == "SCHEDULED":
            if not has_initial_prematch:
                need_summary = True
                trigger_reason = "赛前初盘完整前瞻"
                narrative_mode = "PREMATCH_INITIAL"
            elif mins_to_ko > 360 and latest_prematch_at is not None and (
                now_utc - latest_prematch_at >= timedelta(hours=6)
            ):
                need_summary = True
                trigger_reason = "赛前每6小时周期情报更新"
                narrative_mode = "PREMATCH_CYCLE"
            elif mins_to_ko <= 60 and not last_auto_meta.get("lineup_confirmed"):
                need_summary = True
                trigger_reason = "官方首发与替补深度拆解"
                narrative_mode = "LINEUP"
            elif (
                95 < mins_to_ko <= 360
                and "PREMATCH_6H" not in completed_auto_modes
                and "LINEUP" not in completed_auto_modes
            ):
                need_summary = True
                trigger_reason = "赛前6小时最新情报校准"
                narrative_mode = "PREMATCH_6H"

        elif norm_status in ("IN_PLAY", "PAUSED", "EXTRA_TIME", "PENALTIES"):
            live_minute, _live_clock_label = parse_clock_info(status_obj, norm_status)
            last_live_minute = int(last_auto_snap.get("minute") or 0) if last_auto_snap else 0
            latest_live_mode = str(get_snap_meta(last_snap).get("narrative_mode") or "").upper() if last_snap else ""
            pending_live_nodes = [
                node for node in periodic_nodes
                if live_minute >= node and node not in completed_periodic_nodes
            ]
            kickoff_checkpoint_pending = latest_live_mode in (
                "PREMATCH_INITIAL", "PREMATCH_6H", "PREMATCH_CYCLE", "PREMATCH_INTEL", "LINEUP"
            )
            late_live_node_pending = live_minute > 75 and live_minute != last_live_minute
            halftime_pending = norm_status == "PAUSED" and "HALFTIME" not in completed_auto_modes
            need_summary = (
                not bool(last_snap)
                or kickoff_checkpoint_pending
                or bool(pending_live_nodes)
                or late_live_node_pending
                or halftime_pending
            )

        elif norm_status == "FINISHED":
            if prev_match.get("status") != "FINISHED" or "FULLTIME" not in completed_auto_modes:
                need_summary = True
                trigger_reason = "赛后战术复盘与展望"
                narrative_mode = "FULLTIME"

    minute_val, clock_label = parse_clock_info(status_obj, norm_status)
    # 独立保存轻量比赛时钟锚点：每次 /tick 都更新，不创建概率快照。
    display_clock = str(status_obj.get("displayClock") or "").strip()
    clock_seconds = max(0, minute_val * 60)
    mmss = re.match(r"^(\d{1,3}):(\d{2})$", display_clock)
    if mmss:
        period = int(status_obj.get("period") or 1)
        clock_seconds = int(mmss.group(1)) * 60 + int(mmss.group(2))
        if period == 2 and clock_seconds <= 45 * 60:
            clock_seconds += 45 * 60
        elif period == 3 and clock_seconds <= 15 * 60:
            clock_seconds += 90 * 60
        elif period == 4 and clock_seconds <= 15 * 60:
            clock_seconds += 105 * 60
    elif norm_status in ("IN_PLAY", "EXTRA_TIME"):
        clock_seconds = minute_val * 60
    elif norm_status == "PENALTIES":
        clock_seconds = 120 * 60
    clock_patch = {
        "status": norm_status,
        "home_score": home_score,
        "away_score": away_score,
        "clock_minute": minute_val,
        "clock_label": clock_label,
        "clock_seconds": clock_seconds,
        "clock_observed_at": now_utc.isoformat(),
    }
    clock_patch.update(score_breakdown)
    # Cup stage is optional provider metadata; preserve the last known value when ESPN omits it.
    if round_label:
        clock_patch["round_label"] = round_label
    # If the global snapshot batch missed this match (e.g. Supabase timeout),
    # verify the indexed FULLTIME idempotency key before paying for another AI call.
    # Fail closed on lookup errors: the next tick can retry when Supabase recovers.
    if (
        need_summary
        and norm_status == "FINISHED"
        and narrative_mode == "FULLTIME"
        and not is_manual_force
    ):
        try:
            fulltime_guard_resp = await client.get(
                f"{SUPABASE_URL}/rest/v1/prediction_snapshots",
                params={
                    "select": "id",
                    "match_id": f"eq.{match_id}",
                    "top_scores->_dfis_meta->>auto_dedupe_key": "eq.postmatch_fulltime",
                    "limit": "1",
                },
                headers=supa_headers(),
            )
            if fulltime_guard_resp.status_code != 200:
                raise RuntimeError(
                    f"FULLTIME idempotency lookup HTTP {fulltime_guard_resp.status_code}: "
                    f"{fulltime_guard_resp.text[:240]}"
                )
            if fulltime_guard_resp.json():
                print(
                    f"[FULLTIME_DEDUPE] existing automatic report found; skip AI regeneration for {match_id}",
                    flush=True,
                )
                try:
                    state_resp = await client.patch(
                        f"{SUPABASE_URL}/rest/v1/matches_history?match_id=eq.{match_id}",
                        headers=supa_headers(),
                        json=clock_patch,
                    )
                    state_resp.raise_for_status()
                except Exception as state_exc:
                    print(
                        f"[FULLTIME_DEDUPE] final status sync failed for {match_id}: "
                        f"{type(state_exc).__name__}: {state_exc}",
                        flush=True,
                    )
                return None
        except Exception as guard_exc:
            print(
                f"[FULLTIME_DEDUPE] lookup failed; skip AI generation for {match_id}: "
                f"{type(guard_exc).__name__}: {guard_exc}",
                flush=True,
            )
            return None
    # Lightweight ticks still persist the clock immediately. Full prediction
    # ticks merge this clock payload into the model-state PATCH below, avoiding
    # two separate writes to the same matches_history row on every live update.
    if not need_summary:
        try:
            clock_resp = await client.patch(
                f"{SUPABASE_URL}/rest/v1/matches_history?match_id=eq.{match_id}",
                headers=supa_headers(),
                json=clock_patch,
            )
            clock_resp.raise_for_status()
        except Exception as exc:
            print(f"[CLOCK] anchor update failed for {match_id}: {type(exc).__name__}: {exc}")

    if not need_summary:
        # Refresh only the visible live box score on every /tick pass.
        # This patches the latest snapshot's metadata in place: no new prediction
        # snapshot, no Bayesian evidence update, and no score-matrix recalculation.
        if norm_status in ("IN_PLAY", "PAUSED", "EXTRA_TIME", "PENALTIES") and last_snap:
            try:
                if clean_espn_id.isdigit() and league_slug != "db_fallback":
                    live_sum_url = f"{ESPN_BASE}/{league_slug}/summary?event={clean_espn_id}"
                    live_sum_resp = await client.get(
                        live_sum_url, timeout=8.0, headers=ESPN_HEADERS
                    )
                    if live_sum_resp.status_code == 200:
                        live_summary = live_sum_resp.json()
                        live_stats = extract_all_boxscore_stats(live_summary, home_team_id)
                        live_events = extract_concrete_events(
                            live_summary, home_team_id, home_team, away_team
                        )

                        # Prefer the match-specific summary header over a lagging
                        # league scoreboard and reconcile any goal already present
                        # in ESPN's event feed before deciding whether AI is due.
                        summary_header = live_summary.get("header") or {}
                        summary_competitions = summary_header.get("competitions") or []
                        summary_comp = (
                            summary_competitions[0]
                            if summary_competitions and isinstance(summary_competitions[0], dict)
                            else None
                        )
                        if summary_comp:
                            summary_event = {
                                "id": clean_espn_id,
                                "date": summary_header.get("date") or summary_comp.get("date") or match_date,
                                "status": summary_header.get("status") or summary_comp.get("status") or {},
                                "competitions": [summary_comp],
                            }
                            summary_state = _minimal_scoreboard_state(
                                summary_event, league_cn, now_utc
                            )
                            if summary_state:
                                summary_status = str(summary_state.get("status") or "SCHEDULED").upper()
                                if (
                                    summary_status != "SCHEDULED"
                                    or norm_status not in ("IN_PLAY", "PAUSED", "EXTRA_TIME", "PENALTIES")
                                ):
                                    norm_status = summary_status
                                home_score = max(
                                    int(home_score or 0),
                                    int(summary_state.get("home_score") or 0),
                                    int(prev_match.get("home_score") or 0),
                                )
                                away_score = max(
                                    int(away_score or 0),
                                    int(summary_state.get("away_score") or 0),
                                    int(prev_match.get("away_score") or 0),
                                )
                                if int(summary_state.get("clock_minute") or 0) > minute_val:
                                    minute_val = int(summary_state.get("clock_minute") or 0)
                                    clock_label = str(summary_state.get("clock_label") or f"{minute_val}'")
                                clock_seconds = max(
                                    int(clock_seconds or 0),
                                    int(summary_state.get("clock_seconds") or 0),
                                    minute_val * 60,
                                )
                                summary_competitors = summary_comp.get("competitors") or []
                                summary_home = next(
                                    (c for c in summary_competitors if c.get("homeAway") == "home"),
                                    summary_competitors[0] if summary_competitors else {},
                                )
                                summary_away = next(
                                    (c for c in summary_competitors if c.get("homeAway") == "away"),
                                    summary_competitors[1] if len(summary_competitors) > 1 else {},
                                )
                                score_breakdown = extract_match_score_breakdown(
                                    summary_home, summary_away,
                                    summary_header.get("status") or summary_comp.get("status") or status_obj,
                                )
                                if score_breakdown.get("regulation_score_known"):
                                    home_score = int(score_breakdown["regulation_home_score"] or 0) + int(score_breakdown["extra_time_home_score"] or 0)
                                    away_score = int(score_breakdown["regulation_away_score"] or 0) + int(score_breakdown["extra_time_away_score"] or 0)

                        # The event ledger can lead both the score and clock fields.
                        live_score_evidence = live_events + events_from_snapshots(match_snaps)
                        home_score, away_score = reconcile_score_from_events(
                            home_score, away_score, live_score_evidence
                        )
                        if score_breakdown.get("regulation_score_known"):
                            # Do not let an old contaminated aggregate score override
                            # the verified regulation + extra-time result.
                            home_score = int(score_breakdown["regulation_home_score"] or 0) + int(score_breakdown["extra_time_home_score"] or 0)
                            away_score = int(score_breakdown["regulation_away_score"] or 0) + int(score_breakdown["extra_time_away_score"] or 0)
                        else:
                            home_score = max(home_score, int(prev_match.get("home_score") or 0))
                            away_score = max(away_score, int(prev_match.get("away_score") or 0))
                        reconciled_minute, reconciled_clock_label = reconcile_clock_from_events(
                            minute_val, clock_label, live_score_evidence
                        )
                        if reconciled_minute > minute_val:
                            minute_val = reconciled_minute
                            clock_label = reconciled_clock_label or f"{minute_val}'"
                            clock_seconds = max(int(clock_seconds or 0), minute_val * 60)
                        clock_patch.update({
                            "status": norm_status,
                            "home_score": home_score,
                            "away_score": away_score,
                            "clock_minute": minute_val,
                            "clock_label": clock_label,
                            "clock_seconds": clock_seconds,
                        })
                        clock_patch.update(score_breakdown)

                        # Match facts are written before the expensive model path.
                        # A goal may have been stored by the fast lane already, so
                        # compare against the latest prediction snapshot as well.
                        snapshot_home_score = prev_meta.get("home_score")
                        snapshot_away_score = prev_meta.get("away_score")
                        if snapshot_home_score is None:
                            snapshot_home_score = prev_match.get("home_score") or 0
                        if snapshot_away_score is None:
                            snapshot_away_score = prev_match.get("away_score") or 0
                        try:
                            snapshot_score_changed = (
                                int(snapshot_home_score) != int(home_score)
                                or int(snapshot_away_score) != int(away_score)
                            )
                        except (TypeError, ValueError):
                            snapshot_score_changed = (
                                (home_score, away_score) != (
                                    int(prev_match.get("home_score") or 0),
                                    int(prev_match.get("away_score") or 0),
                                )
                            )

                        prev_seen_uids_light = set(prev_meta.get("seen_event_uids") or [])
                        reported_event_keys_light = reported_event_identity_keys(match_snaps)
                        newly_observed_light = [
                            event for event in live_events
                            if str(event.get("uid") or "") not in prev_seen_uids_light
                            and event_identity_key(event) not in reported_event_keys_light
                        ]
                        historical_unreported_light = unreported_events_from_snapshots(match_snaps)
                        light_event_candidates = {}
                        for event in newly_observed_light + historical_unreported_light:
                            identity = event_identity_key(event)
                            if identity:
                                light_event_candidates[identity] = event
                        light_new_events = select_unseen_event_batch(
                            list(light_event_candidates.values())
                        )
                        light_new_events.extend(synthesize_yellow_card_events(
                            stats=live_stats,
                            prev_meta=prev_meta,
                            minute=minute_val,
                            clock_label=clock_label,
                            existing_events=live_events,
                        ))

                        last_light_minute = int(last_auto_snap.get("minute") or 0) if last_auto_snap else 0
                        pending_light_nodes = [
                            node for node in periodic_nodes
                            if minute_val >= node and node not in completed_periodic_nodes
                        ]
                        latest_light_mode = str(get_snap_meta(last_snap).get("narrative_mode") or "").upper()
                        live_phase_light = norm_status in ("IN_PLAY", "EXTRA_TIME", "PENALTIES")
                        kickoff_light = live_phase_light and latest_light_mode in (
                            "PREMATCH_INITIAL", "PREMATCH_6H", "PREMATCH_CYCLE", "PREMATCH_INTEL", "LINEUP"
                        )
                        second_half_light = (
                            live_phase_light
                            and minute_val >= 45
                            and (
                                str(prev_match.get("status") or "").upper() == "PAUSED"
                                or ("HALFTIME" in completed_auto_modes and latest_light_mode == "HALFTIME")
                            )
                        )
                        late_light = (
                            live_phase_light
                            and minute_val > 75
                            and minute_val != last_light_minute
                            and not pending_light_nodes
                        )
                        halftime_light = norm_status == "PAUSED" and "HALFTIME" not in completed_auto_modes
                        status_changed_light = str(prev_match.get("status") or "").upper() != norm_status
                        should_run_live_model = bool(
                            light_new_events
                            or snapshot_score_changed
                            or kickoff_light
                            or second_half_light
                            or pending_light_nodes
                            or late_light
                            or halftime_light
                            or (status_changed_light and norm_status == "FINISHED")
                        )
                        if norm_status == "FINISHED" and "FULLTIME" not in completed_auto_modes:
                            need_summary = True
                            trigger_reason = "赛后战术复盘与展望"
                            narrative_mode = "FULLTIME"
                            prefetched_summary = live_summary
                        elif should_run_live_model:
                            need_summary = True
                            prefetched_summary = live_summary

                        live_state_write = await client.patch(
                            f"{SUPABASE_URL}/rest/v1/matches_history",
                            params={"match_id": f"eq.{match_id}"},
                            headers=supa_headers(),
                            json=clock_patch,
                        )
                        live_state_write.raise_for_status()
                        prev_match.update(clock_patch)
                        update_cached_match_rows([{"match_id": match_id, **clock_patch}])

                        # A confirmed non-own goal must be represented by at least
                        # one SOT, even if ESPN's cumulative box score lags the event.
                        for side, side_key in (("h", "HOME"), ("a", "AWAY")):
                            raw_sot = live_stats.get(f"sot_{side}")
                            raw_shots = live_stats.get(f"shots_{side}")
                            event_goals = sum(
                                1 for event in live_events
                                if event.get("type") == "goal"
                                and not event.get("is_own_goal")
                                and event.get("side_key") == side_key
                            )
                            if raw_sot is not None or event_goals > 0:
                                try:
                                    live_stats[f"sot_{side}"] = max(
                                        int(raw_sot or 0), event_goals
                                    )
                                except (TypeError, ValueError):
                                    live_stats[f"sot_{side}"] = event_goals
                            if live_stats.get(f"sot_{side}") is not None:
                                try:
                                    live_stats[f"shots_{side}"] = max(
                                        int(raw_shots or 0),
                                        int(live_stats[f"sot_{side}"]),
                                    )
                                except (TypeError, ValueError):
                                    live_stats[f"shots_{side}"] = live_stats[f"sot_{side}"]

                        latest_top_scores = dict(last_snap.get("top_scores") or {})
                        latest_meta = dict(latest_top_scores.get("_dfis_meta") or {})
                        live_stat_keys = (
                            "poss_h", "poss_a", "shots_h", "shots_a",
                            "sot_h", "sot_a", "corners_h", "corners_a",
                            "fouls_h", "fouls_a", "offsides_h", "offsides_a",
                            "saves_h", "saves_a", "yellow_h", "yellow_a",
                            "red_h", "red_a", "pass_pct_h", "pass_pct_a",
                        )
                        for key in live_stat_keys:
                            if live_stats.get(key) is not None:
                                latest_meta[key] = live_stats[key]
                        # Preserve the last model snapshot's score baseline when a
                        # score change has already scheduled a full live-model update.
                        # Writing the new score into this old snapshot here would make
                        # the main pipeline believe the score had not changed, silently
                        # swallowing the goal-triggered report.
                        if not snapshot_score_changed:
                            latest_meta.update({
                                "home_score": home_score,
                                "away_score": away_score,
                                "live_score_synced_at": now_utc.isoformat(),
                            })
                        latest_meta.update({
                            "clock_minute": minute_val,
                            "clock_label": clock_label,
                            "clock_seconds": clock_seconds,
                        })
                        latest_meta["live_stats_updated_at"] = now_utc.isoformat()
                        latest_meta["live_stats_source"] = "ESPN"
                        latest_top_scores["_dfis_meta"] = latest_meta

                        snap_match_id = str(last_snap.get("match_id") or match_id)
                        snap_created_at = str(last_snap.get("created_at") or "")
                        if snap_created_at:
                            snap_filter = (
                                f"match_id=eq.{urllib.parse.quote(snap_match_id, safe='')}"
                                f"&created_at=eq.{urllib.parse.quote(snap_created_at, safe='')}"
                            )
                            stats_patch = await client.patch(
                                f"{SUPABASE_URL}/rest/v1/prediction_snapshots?{snap_filter}",
                                headers=supa_headers(),
                                json={"top_scores": latest_top_scores},
                            )
                            ensure_successful_writes(
                                (("live stats metadata patch", stats_patch),), match_id
                            )
                            # Keep this worker's in-memory snapshot index aligned with
                            # the persisted row so the same score change is not retriggered
                            # on every subsequent tick.
                            last_snap["top_scores"] = latest_top_scores
            except Exception as exc:
                print(f"[LIVE_STATS] refresh failed for {match_id}: {type(exc).__name__}: {exc}")

        if (
            not need_summary
            and not is_manual_force
            and norm_status == "FINISHED"
            and ratings_map is not None
            and prev_match
            and not prev_match.get("is_learned")
        ):
            prev_match["status"] = "FINISHED"
            prev_match["home_score"] = home_score
            prev_match["away_score"] = away_score
            # A light /tick pass can detect the final whistle without entering
            # the full prediction path. Fetch the match summary here so player
            # match statistics are not skipped on that route.
            if clean_espn_id.isdigit() and league_slug != "db_fallback" and match_snaps:
                try:
                    final_sum_url = f"{ESPN_BASE}/{league_slug}/summary?event={clean_espn_id}"
                    final_sum_resp = await client.get(
                        final_sum_url, timeout=8.0, headers=ESPN_HEADERS
                    )
                    if final_sum_resp.status_code == 200:
                        final_summary = final_sum_resp.json()
                        final_player_performances = extract_player_match_performances(
                            final_summary, home_team_id
                        )
                        final_snap = match_snaps[-1]
                        final_top_scores = dict(final_snap.get("top_scores") or {})
                        final_meta = dict(final_top_scores.get("_dfis_meta") or {})
                        final_meta["player_match_performances"] = final_player_performances
                        final_meta["player_performance_status"] = (
                            "collected" if final_player_performances else "no_player_rows"
                        )
                        final_meta["player_performance_source"] = (
                            "ESPN_summary_boxscore.players" if final_player_performances else None
                        )
                        final_meta["player_performance_collected_at"] = now_utc.isoformat()
                        final_top_scores["_dfis_meta"] = final_meta
                        final_snap["top_scores"] = final_top_scores
                        final_created_at = str(final_snap.get("created_at") or "")
                        if final_created_at:
                            final_filter = (
                                f"match_id=eq.{urllib.parse.quote(str(final_snap.get('match_id') or match_id), safe='')}"
                                f"&created_at=eq.{urllib.parse.quote(final_created_at, safe='')}"
                            )
                            final_patch = await client.patch(
                                f"{SUPABASE_URL}/rest/v1/prediction_snapshots?{final_filter}",
                                headers=supa_headers(),
                                json={"top_scores": final_top_scores},
                            )
                            ensure_successful_writes(
                                (("final player performance snapshot patch", final_patch),), match_id
                            )
                except Exception as exc:
                    print(f"[PLAYER_PERFORMANCE] final summary fetch failed for {match_id}: {type(exc).__name__}: {exc}")
            await persist_learned_match(client, prev_match, match_snaps, ratings_map)
        if not need_summary:
            return None

    async def get_summary_json() -> Dict[str, Any]:
        if prefetched_summary is not None:
            return prefetched_summary
        if clean_espn_id.isdigit() and league_slug != "db_fallback":
            try:
                sum_url = f"{ESPN_BASE}/{league_slug}/summary?event={clean_espn_id}"
                s_resp = await client.get(sum_url, timeout=8.0, headers=ESPN_HEADERS)
                return s_resp.json() if s_resp.status_code == 200 else {}
            except Exception:
                return {}
        return {}

    summary_data, home_form, away_form = await asyncio.gather(
        get_summary_json(),
        fetch_team_recent_form(
            client, league_slug, home_team_id, home_team, match_date,
            target_is_home=(venue_advantage_side == "home"),
            neutral_site=neutral_site, ratings_map=ratings_map,
            existing_matches=existing_matches, existing_snaps=existing_snaps,
            membership_league=home_membership.get("tier_key"),
            membership_namespace=home_membership.get("namespace"),
            membership_observed_at=home_membership.get("observed_at"),
        ),
        fetch_team_recent_form(
            client, league_slug, away_team_id, away_team, match_date,
            target_is_home=(venue_advantage_side == "away"),
            neutral_site=neutral_site, ratings_map=ratings_map,
            existing_matches=existing_matches, existing_snaps=existing_snaps,
            membership_league=away_membership.get("tier_key"),
            membership_namespace=away_membership.get("namespace"),
            membership_observed_at=away_membership.get("observed_at"),
        ),
    )

    # The all-team schedule can reveal a club's real domestic division even
    # when the active fixture is in Europe or a cup. Persist only actual
    # domestic schedule evidence; never infer a tier from a UEFA/cup fixture.
    await asyncio.gather(
        _persist_domestic_membership_from_form(client, home_identity, home_form),
        _persist_domestic_membership_from_form(client, away_identity, away_form),
    )

    comp_prof = get_comp_profile(league_slug, league_cn)
    base_disp = float(comp_prof["tail_disp"])

    # Extract official starters and substitutes before calculating prematch lambdas.
    box_stats = extract_all_boxscore_stats(summary_data, home_team_id)
    if force_lineup_poll and norm_status == "SCHEDULED" and not box_stats["lineup_confirmed"]:
        print("[LINEUP_POLL] official XI not confirmed", {
            "match_id": match_id,
            "home_starters": len(box_stats.get("home_starters") or []),
            "away_starters": len(box_stats.get("away_starters") or []),
            "home_bench": len(box_stats.get("home_bench") or []),
            "away_bench": len(box_stats.get("away_bench") or []),
            "summary_available": bool(summary_data),
        }, flush=True)
        return None
    box_stats["player_match_performances"] = extract_player_match_performances(summary_data, home_team_id)
    box_stats["league_slug"] = league_slug
    box_stats["team_ids"] = [home_team_id, away_team_id]
    player_profiles = await fetch_espn_player_profiles(client, league_slug, summary_data, box_stats)
    # Learn player ability only from archived matches strictly before this kickoff.
    # This prevents current/future match leakage and lets each completed match
    # improve future starting-XI and substitution evaluations.
    archived_player_profiles = build_archived_player_profiles(
        (ratings_map or {}).get("_match_feature_archive", []),
        match_date,
    )
    for player_key, archived_profile in archived_player_profiles.items():
        season_profile = player_profiles.get(player_key)
        if season_profile is None:
            season_profile = next(
                (value for name, value in player_profiles.items()
                 if _clean_player_key(name) == player_key),
                None,
            )
        if season_profile is None:
            player_profiles[player_key] = archived_profile
            continue

        # Merge each skill dimension independently. A better-supported archive
        # for attack must not erase defensive data available only from ESPN
        # season stats (and vice versa). Never sum overlapping sources.
        merged = dict(season_profile)
        dimension_reliability: Dict[str, float] = {}
        for dimension in ("attack", "defense", "creation", "finishing", "progression", "goalkeeping"):
            season_value = season_profile.get(dimension)
            archive_value = archived_profile.get(dimension)
            season_rel = float(season_profile.get("reliability") or 0.0)
            archive_rel = float(archived_profile.get("reliability") or 0.0)
            if archive_value is None and season_value is not None:
                chosen, chosen_rel = season_value, season_rel
            elif season_value is None and archive_value is not None:
                chosen, chosen_rel = archive_value, archive_rel
            elif archive_value is not None and season_value is not None and archive_rel > season_rel:
                chosen, chosen_rel = archive_value, archive_rel
            else:
                chosen, chosen_rel = season_value, season_rel
            merged[dimension] = chosen
            if chosen is not None:
                dimension_reliability[dimension] = chosen_rel
        merged["dimension_reliability"] = dimension_reliability
        merged["reliability"] = max(
            float(season_profile.get("reliability") or 0.0),
            float(archived_profile.get("reliability") or 0.0),
        )
        merged["minutes"] = max(
            float(season_profile.get("minutes") or 0.0),
            float(archived_profile.get("minutes") or 0.0),
        )
        merged["appearances"] = max(
            float(season_profile.get("appearances") or 0.0),
            float(archived_profile.get("appearances") or 0.0),
        )
        merged["source"] = "merged_espn_season_and_archived_match_profiles"
        merged["athlete_id"] = season_profile.get("athlete_id") or archived_profile.get("athlete_id")
        merged["archive_source"] = archived_profile.get("source")
        player_profiles[player_key] = merged
    box_stats["archived_player_profile_count"] = len(archived_player_profiles)

    # Pull explicit ESPN injury reports only for scheduled matches. The
    # provider's match-summary injury array remains the first source; domestic
    # league reports fill the pre-match gap when the fixture itself is a cup.
    if norm_status == "SCHEDULED":
        injury_context = await fetch_pre_match_injury_context(
            client=client,
            league_slug=league_slug,
            home_team=home_team,
            away_team=away_team,
            home_form=home_form,
            away_form=away_form,
            box_stats=box_stats,
        )
    else:
        injury_context = {
            "available": False,
            "source": "pre_match_injury_feed_not_polled_for_live_match",
            "home": {"count": 0, "players": []},
            "away": {"count": 0, "players": []},
        }
    box_stats["injury_context"] = injury_context
    box_stats["injury_records_present"] = bool(
        (injury_context.get("home") or {}).get("players")
        or (injury_context.get("away") or {}).get("players")
    )
    box_stats["injury_data_available"] = bool(injury_context.get("available"))
    for side, team_name in (("home", home_team), ("away", away_team)):
        for injury in (injury_context.get(side) or {}).get("players") or []:
            label = f"{team_name}: {injury.get('athlete_name')} ({injury.get('status')})"
            if injury.get("athlete_name") and label not in box_stats["espn_injuries"]:
                box_stats["espn_injuries"].append(label)

    all_events = extract_concrete_events(summary_data, home_team_id, home_team, away_team)

    # A match-specific summary can be fresher than the league scoreboard used
    # to build this tick's event record. Reconcile its competition score/clock
    # before model inputs are created, so the scoreline matrix never starts from
    # a stale 0-0 when ESPN summary already reports a goal.
    summary_header = summary_data.get("header") or {}
    summary_competitions = summary_header.get("competitions") or []
    summary_comp = (
        summary_competitions[0]
        if summary_competitions and isinstance(summary_competitions[0], dict)
        else None
    )
    if summary_comp:
        summary_event = {
            "id": clean_espn_id,
            "date": summary_header.get("date") or summary_comp.get("date") or match_date,
            "status": summary_header.get("status") or summary_comp.get("status") or {},
            "competitions": [summary_comp],
        }
        summary_state = _minimal_scoreboard_state(summary_event, league_cn, now_utc)
        if summary_state:
            summary_status = str(summary_state.get("status") or "SCHEDULED").upper()
            if (
                summary_status != "SCHEDULED"
                or norm_status not in ("IN_PLAY", "PAUSED", "EXTRA_TIME", "PENALTIES", "FINISHED")
            ):
                norm_status = summary_status
            home_score = max(
                int(home_score or 0),
                int(summary_state.get("home_score") or 0),
                int(prev_match.get("home_score") or 0),
            )
            away_score = max(
                int(away_score or 0),
                int(summary_state.get("away_score") or 0),
                int(prev_match.get("away_score") or 0),
            )
            if int(summary_state.get("clock_minute") or 0) > minute_val:
                minute_val = int(summary_state.get("clock_minute") or 0)
                clock_label = str(summary_state.get("clock_label") or f"{minute_val}'")
            clock_seconds = max(
                int(clock_seconds or 0),
                int(summary_state.get("clock_seconds") or 0),
                minute_val * 60,
            )
            summary_competitors = summary_comp.get("competitors") or []
            summary_home = next(
                (c for c in summary_competitors if c.get("homeAway") == "home"),
                summary_competitors[0] if summary_competitors else {},
            )
            summary_away = next(
                (c for c in summary_competitors if c.get("homeAway") == "away"),
                summary_competitors[1] if len(summary_competitors) > 1 else {},
            )
            if summary_home and summary_away:
                score_breakdown = extract_match_score_breakdown(
                    summary_home, summary_away,
                    summary_header.get("status") or summary_comp.get("status") or status_obj,
                )
            clock_patch.update({
                "status": norm_status,
                "home_score": home_score,
                "away_score": away_score,
                "clock_minute": minute_val,
                "clock_label": clock_label,
                "clock_seconds": clock_seconds,
            })
            clock_patch.update(score_breakdown)

    # ESPN's summary keyEvents may advance before header.competitions score/clock.
    # A credited goal/event clock is a lower bound: never let the visible match row
    # remain behind an already-observed goal or card in the same provider payload.
    # The previously persisted event ledger also covers providers that return only
    # a rolling keyEvents window. Deduplicate by provider UID before counting goals.
    score_events_by_uid = {}
    for event in all_events + events_from_snapshots(match_snaps):
        uid = str(event.get("uid") or "")
        if uid:
            score_events_by_uid[uid] = event
    score_clock_evidence = list(score_events_by_uid.values())
    provider_score_pair = (home_score, away_score)
    home_score, away_score = reconcile_score_from_events(
        home_score, away_score, score_clock_evidence
    )
    previous_minute = minute_val
    minute_val, observed_clock_label = reconcile_clock_from_events(
        minute_val, clock_label, score_clock_evidence
    )
    if minute_val > previous_minute:
        clock_label = observed_clock_label or f"{minute_val}'"
        clock_seconds = max(clock_seconds, minute_val * 60)
    clock_patch.update({
        "home_score": home_score,
        "away_score": away_score,
        "clock_minute": minute_val,
        "clock_label": clock_label,
        "clock_seconds": clock_seconds,
    })
    if (home_score, away_score) != provider_score_pair:
        print(
            "[LIVE_SCORE_RECONCILED]",
            {"match_id": match_id, "provider": provider_score_pair,
             "event_ledger": (home_score, away_score), "clock": clock_label},
            flush=True,
        )

    # Keep visible live shot counters coherent with the goal-event ledger.
    # A credited non-own goal is necessarily a shot on target, even when the
    # provider's cumulative SOT counter is one refresh behind the score event.
    # Preserve raw provider values for auditing; never count own goals as shots.
    for side, side_key in (("h", "HOME"), ("a", "AWAY")):
        raw_sot = box_stats.get(f"sot_{side}")
        raw_shots = box_stats.get(f"shots_{side}")
        event_goals = sum(
            1 for event in all_events
            if event.get("type") == "goal"
            and not event.get("is_own_goal")
            and event.get("side_key") == side_key
        )
        try:
            provider_sot = max(0, int(raw_sot)) if raw_sot is not None else 0
        except (TypeError, ValueError):
            provider_sot = 0
        try:
            provider_shots = max(0, int(raw_shots)) if raw_shots is not None else 0
        except (TypeError, ValueError):
            provider_shots = 0
        reconciled_sot = max(provider_sot, event_goals)
        box_stats[f"provider_sot_{side}"] = raw_sot
        box_stats[f"provider_shots_{side}"] = raw_shots
        if raw_sot is not None or event_goals > 0:
            box_stats[f"sot_{side}"] = reconciled_sot
        if raw_shots is not None or event_goals > 0:
            box_stats[f"shots_{side}"] = max(provider_shots, reconciled_sot)
        box_stats[f"sot_goal_reconciliation_{side}"] = {
            "provider_sot": raw_sot,
            "non_own_goal_events": event_goals,
            "display_sot": box_stats.get(f"sot_{side}"),
            "applied": reconciled_sot > provider_sot,
        }

    home_rot = compute_team_lineup_rotation(
        team_name=home_team, current_starters=box_stats["home_starters"],
        current_match_id=match_id, current_match_date=match_date,
        existing_matches=existing_matches, existing_snaps=existing_snaps,
    )
    away_rot = compute_team_lineup_rotation(
        team_name=away_team, current_starters=box_stats["away_starters"],
        current_match_id=match_id, current_match_date=match_date,
        existing_matches=existing_matches, existing_snaps=existing_snaps,
    )

    base_h, base_a = estimate_base_lambdas(
        comp,
        home_comp,
        away_comp,
        home_team,
        away_team,
        home_form,
        away_form,
        ratings_map=ratings_map,
        league_slug=league_slug,
        league_cn=league_cn,
        match_id=match_id,
        match_context={
            "neutral_site": neutral_site,
            "venue_advantage_side": venue_advantage_side,
            "venue_name": venue_name,
            "home_schedule": team_schedule_context(home_team, match_id, match_date, existing_matches),
            "away_schedule": team_schedule_context(away_team, match_id, match_date, existing_matches),
            "lineup_confirmed": bool(box_stats.get("lineup_confirmed")),
            "injury_context": injury_context,
            "player_profiles": player_profiles,
            "home_lineup": asdict(calculate_live_lineup_strength(
                starters=box_stats["home_starters"], bench=box_stats["home_bench"],
                all_events=[], side_key="HOME", minute=0, rotated_count=home_rot["rotated_count"],
                frequent_starters=home_rot.get("frequent_starters"), team_rating=(ratings_map or {}).get(home_team),
                frequent_starter_tags=home_rot.get("frequent_starter_tags"),
                player_profiles=player_profiles,
            )),
            "match_date": match_date,
            "away_lineup": asdict(calculate_live_lineup_strength(
                starters=box_stats["away_starters"], bench=box_stats["away_bench"],
                all_events=[], side_key="AWAY", minute=0, rotated_count=away_rot["rotated_count"],
                frequent_starters=away_rot.get("frequent_starters"), team_rating=(ratings_map or {}).get(away_team),
                frequent_starter_tags=away_rot.get("frequent_starter_tags"),
                player_profiles=player_profiles,
            )),
        },
    )

    matchup_audit = (ratings_map or {}).get("_matchup_context_by_match", {}).get(str(match_id))
    injury_diagnostics = (
        (matchup_audit or {}).get("pre_match_context") or {}
    ).get("injury_context") or {}
    box_stats["injury_adjustment_applied"] = bool(injury_diagnostics.get("applied"))
    box_stats["injury_adjustment_diagnostics"] = injury_diagnostics

    # Auditable bridge: prove which archived player profiles matched the announced
    # XI/bench and record the actual lineup factors passed into the lambda model.
    def _matched_archived_players(names: List[str]) -> List[str]:
        matched = []
        for raw_name in names or []:
            clean_name = _clean_player_key(str(raw_name or ""))
            compact_name = re.sub(r"[^a-z0-9]+", "", clean_name.casefold())
            if clean_name in archived_player_profiles or compact_name in archived_player_profiles:
                matched.append(str(raw_name))
        return matched

    home_archived_used = _matched_archived_players(
        list(box_stats.get("home_starters") or []) + list(box_stats.get("home_bench") or [])
    )
    away_archived_used = _matched_archived_players(
        list(box_stats.get("away_starters") or []) + list(box_stats.get("away_bench") or [])
    )
    matchup_audit = (ratings_map or {}).get("_matchup_context_by_match", {}).get(str(match_id))
    if isinstance(matchup_audit, dict):
        pre_context = matchup_audit.get("pre_match_context") or {}
        home_lineup_context = pre_context.get("home_lineup_context") or {}
        away_lineup_context = pre_context.get("away_lineup_context") or {}
        matchup_audit["player_performance_impact"] = {
            "version": "DFIS-player-impact-v2",
            "archived_profiles_available": len(archived_player_profiles),
            "home_archived_profiles_matched": len(home_archived_used),
            "away_archived_profiles_matched": len(away_archived_used),
            "home_archived_players": home_archived_used,
            "away_archived_players": away_archived_used,
            "home_lineup_factor": pre_context.get("home_lineup_factor"),
            "away_lineup_factor": pre_context.get("away_lineup_factor"),
            "home_context_factor": pre_context.get("home_context_factor"),
            "away_context_factor": pre_context.get("away_context_factor"),
            "home_lambda_after_player_context": pre_context.get("lambda_home"),
            "away_lambda_after_player_context": pre_context.get("lambda_away"),
            "home_lineup_available": home_lineup_context.get("available"),
            "away_lineup_available": away_lineup_context.get("available"),
            "interpretation": "Matched profile counts are availability evidence; lineup factors are the applied model modifiers.",
        }

    prev_seen_uids = set(prev_meta.get("seen_event_uids") or [])
    reported_event_keys = reported_event_identity_keys(match_snaps)
    newly_observed_events = [
        event for event in all_events
        if str(event.get("uid") or "") not in prev_seen_uids
        and event_identity_key(event) not in reported_event_keys
    ]
    # Recover secondary events swallowed by pre-fix snapshots (e.g. a goal and
    # yellow card saved together under only the goal stage label).
    historical_unreported_events = unreported_events_from_snapshots(match_snaps)
    # Scoreboards can publish a confirmed score before ESPN publishes the
    # matching keyEvent. Synthesize an explicitly marked, player-unknown goal
    # so the score change still triggers a goal report and a full probability
    # recalculation instead of silently updating only matches_history.
    previous_snapshot_home = prev_meta.get("home_score")
    previous_snapshot_away = prev_meta.get("away_score")
    if previous_snapshot_home is None:
        previous_snapshot_home = prev_match.get("home_score") or 0
    if previous_snapshot_away is None:
        previous_snapshot_away = prev_match.get("away_score") or 0
    score_reconciled_goals = synthesize_missing_goal_events(
        previous_home_score=previous_snapshot_home,
        previous_away_score=previous_snapshot_away,
        current_home_score=home_score,
        current_away_score=away_score,
        observed_events=newly_observed_events + historical_unreported_events,
        match_id=match_id,
        minute=minute_val,
        clock_label=clock_label,
        home_name=home_team,
        away_name=away_team,
    )
    event_candidates_by_identity = {}
    for event in newly_observed_events + historical_unreported_events + score_reconciled_goals:
        identity = event_identity_key(event)
        if identity:
            event_candidates_by_identity[identity] = event

    # Deduplicate semantically as well as by provider UID: rolling event feeds
    # can reissue one goal under a changed/missing provider ID.
    new_events = select_unseen_event_batch(list(event_candidates_by_identity.values()))
    # Some feeds update cumulative yellow-card totals before publishing the
    # corresponding key-event row. Preserve that event as a side/minute-level
    # alert so it is not silently lost while waiting for the detailed row.
    new_events.extend(synthesize_yellow_card_events(
        stats=box_stats,
        prev_meta=prev_meta,
        minute=minute_val,
        clock_label=clock_label,
        existing_events=new_events,
    ))
    current_seen_uids = sorted(
        prev_seen_uids | {str(event.get("uid") or "") for event in new_events}
    )

    # Poll lightweight state promptly, but select exactly one scheduled update.
    # Newly observed key events are persisted before the one-time halftime report;
    # the halftime report is emitted on the next poll if still pending.
    automatic_live_update = None
    if not is_manual_force and norm_status in ("IN_PLAY", "PAUSED", "EXTRA_TIME", "PENALTIES"):
        prev_score_pair = (
            int(prev_match.get("home_score") or 0),
            int(prev_match.get("away_score") or 0),
        )
        try:
            snapshot_score_pair = (
                int(prev_meta.get("home_score") if prev_meta.get("home_score") is not None else prev_score_pair[0]),
                int(prev_meta.get("away_score") if prev_meta.get("away_score") is not None else prev_score_pair[1]),
            )
        except (TypeError, ValueError):
            snapshot_score_pair = prev_score_pair
        score_changed = (
            (home_score, away_score) != prev_score_pair
            or (home_score, away_score) != snapshot_score_pair
        )
        status_changed = prev_match.get("status") != norm_status
        last_min = int(last_auto_snap.get("minute") or 0) if last_auto_snap else 0
        pending_periodic_nodes = [
            node for node in periodic_nodes
            if minute_val >= node and node not in completed_periodic_nodes
        ]
        periodic_live_tick = bool(pending_periodic_nodes)
        due_periodic_node = pending_periodic_nodes[0] if pending_periodic_nodes else None
        late_game_tick = (
            norm_status in ("IN_PLAY", "EXTRA_TIME", "PENALTIES")
            and minute_val > 75
            and minute_val != last_min
            and not periodic_live_tick
        )
        latest_snapshot_mode = str(get_snap_meta(last_snap).get("narrative_mode") or "").upper()
        live_phase = norm_status in ("IN_PLAY", "EXTRA_TIME", "PENALTIES")
        # If the service was restarting or a poll was missed at kickoff, the
        # first live tick must still be emitted at minute 3+ (not only 0-2).
        # A persisted prematch snapshot is the one-shot checkpoint: after a live
        # snapshot is written, this condition naturally becomes false.
        kickoff_tick = (
            live_phase
            and (
                (status_changed and prev_match.get("status") == "SCHEDULED")
                or latest_snapshot_mode in ("PREMATCH_INITIAL", "PREMATCH_6H", "PREMATCH_CYCLE", "PREMATCH_INTEL", "LINEUP")
            )
        )
        # Lightweight schedule sync writes provider status before this function;
        # a PAUSED -> IN_PLAY edge can therefore be invisible in prev_match.
        # The last HALFTIME snapshot is a durable one-shot restart checkpoint.
        second_half_restart_tick = (
            live_phase
            and minute_val >= 45
            and (
                (status_changed and prev_match.get("status") == "PAUSED")
                or ("HALFTIME" in completed_auto_modes and latest_snapshot_mode == "HALFTIME")
            )
        )
        new_event_reason = None
        if new_events:
            types_present = {e["type"] for e in new_events}
            has_injury = any(e.get("is_injury") for e in new_events)
            # A mixed batch is one combined event update. Marking it generic is
            # essential: every included event is then persisted as reported.
            if len(types_present) > 1:
                new_event_reason = "关键事件战况更新"
            elif "penalty_awarded" in types_present:
                new_event_reason = "点球判罚战况更新"
            elif "goal" in types_present:
                new_event_reason = "进球战况更新"
            elif "red_card" in types_present:
                new_event_reason = "红牌减员战况更新"
            elif has_injury:
                new_event_reason = "伤退换人战况更新"
            elif "sub" in types_present:
                new_event_reason = "换人调整战况更新"
            elif "yellow_card" in types_present:
                new_event_reason = "黄牌警告战况更新"
            else:
                new_event_reason = "关键事件战况更新"

        automatic_live_update = select_automatic_live_update(
            norm_status=norm_status,
            halftime_completed="HALFTIME" in completed_auto_modes,
            new_event_reason=new_event_reason,
            score_changed=score_changed,
            kickoff_tick=kickoff_tick,
            second_half_restart_tick=second_half_restart_tick,
            periodic_live_tick=periodic_live_tick,
            due_periodic_node=due_periodic_node,
            clock_label=clock_label,
            late_game_tick=late_game_tick,
        )
        if automatic_live_update is None:
            # Even without a new probability snapshot, keep the match row's
            # displayed score/clock aligned with confirmed key-event evidence.
            try:
                stored_minute = int(prev_match.get("clock_minute") or 0)
            except (TypeError, ValueError):
                stored_minute = 0
            stored_score = (
                int(prev_match.get("home_score") or 0),
                int(prev_match.get("away_score") or 0),
            )
            state_needs_sync = (
                stored_score != (home_score, away_score)
                or prev_match.get("status") != norm_status
                or minute_val > stored_minute
                or str(prev_match.get("clock_label") or "") != str(clock_label or "")
            )
            if state_needs_sync:
                state_resp = await client.patch(
                    f"{SUPABASE_URL}/rest/v1/matches_history?match_id=eq.{match_id}",
                    headers=supa_headers(),
                    json=clock_patch,
                )
                ensure_successful_writes((("live score/clock sync", state_resp),), match_id)
                prev_match.update(clock_patch)
            return None

    observation_interval_minutes = 0.0
    if last_snap and last_snap.get("created_at"):
        previous_observation_at = _parse_iso_utc(str(last_snap.get("created_at")), now_utc)
        observation_interval_minutes = max(
            0.0, (now_utc - previous_observation_at).total_seconds() / 60.0
        )

    pxg_payload = compute_incremental_proxy_xg(
        minute=minute_val,
        stats=box_stats,
        new_events=new_events,
        prev_meta=prev_meta,
        observation_interval_minutes=observation_interval_minutes,
    )
    bayes_creation_payload = update_bayesian_creation_state(
        prev_meta=prev_meta,
        minute=minute_val,
        d_proxy_xg_h=pxg_payload["d_proxy_xg_h"],
        d_proxy_xg_a=pxg_payload["d_proxy_xg_a"],
        d_finishing_sot_h=pxg_payload["d_finishing_sot_h"],
        d_finishing_sot_a=pxg_payload["d_finishing_sot_a"],
        d_non_pen_goals_h=pxg_payload["d_non_pen_goals_h"],
        d_non_pen_goals_a=pxg_payload["d_non_pen_goals_a"],
        d_penalty_goals_h=pxg_payload["d_penalty_goals_h"],
        d_penalty_goals_a=pxg_payload["d_penalty_goals_a"],
        creation_reliability_h=pxg_payload["creation_reliability_h"],
        creation_reliability_a=pxg_payload["creation_reliability_a"],
        d_proxy_xg_correction_h=pxg_payload["d_proxy_xg_correction_h"],
        d_proxy_xg_correction_a=pxg_payload["d_proxy_xg_correction_a"],
    )
    # The hazard uses the combined posterior; pure creation remains separately stored.
    bayes_attack_mod_h = bayes_creation_payload["bayes_attack_multiplier_h"]
    bayes_attack_mod_a = bayes_creation_payload["bayes_attack_multiplier_a"]

    if is_manual_force:
        clean_mode = (override_mode or "AUTO").strip().upper()
        if clean_mode in ("PREMATCH_INITIAL", "PREMATCH_6H", "PREMATCH_CYCLE", "PREMATCH_INTEL", "LINEUP", "HALFTIME", "FULLTIME", "LIVE_TICK"):
            narrative_mode = clean_mode
        else:
            if norm_status == "FINISHED":
                narrative_mode = "FULLTIME"
            elif norm_status == "PAUSED":
                narrative_mode = "HALFTIME"
            elif norm_status in ("IN_PLAY", "EXTRA_TIME", "PENALTIES"):
                narrative_mode = "LIVE_TICK"
            else:
                if box_stats["lineup_confirmed"]:
                    narrative_mode = "LINEUP"
                elif last_auto_snap and 0 < mins_to_ko <= 360:
                    narrative_mode = "PREMATCH_6H"
                elif last_auto_snap:
                    narrative_mode = "PREMATCH_INTEL"
                else:
                    narrative_mode = "PREMATCH_INITIAL"

        mode_titles = {
            "PREMATCH_INITIAL": "强制刷新·赛前初盘完整前瞻",
            "PREMATCH_6H": "强制刷新·赛前6小时增量情报",
            "PREMATCH_CYCLE": "强制刷新·赛前每6小时周期情报更新",
            "PREMATCH_INTEL": "强制刷新·赛前情报与伤停校准",
            "LINEUP": "强制刷新·官方首发与替补拆解",
            "HALFTIME": "强制刷新·中场复盘与下半场预测",
            "FULLTIME": "强制刷新·赛后战术复盘与展望",
            "LIVE_TICK": f"强制刷新·即时战况解读 ({clock_label})",
        }
        trigger_reason = mode_titles.get(narrative_mode, "强制刷新战况分析")
    else:
        if norm_status == "SCHEDULED":
            if narrative_mode == "LINEUP":
                if not box_stats["lineup_confirmed"]:
                    return None
                trigger_reason = "官方首发与替补深度拆解"

        elif norm_status in ("IN_PLAY", "PAUSED", "EXTRA_TIME", "PENALTIES"):
            if automatic_live_update is None:
                return None
            trigger_reason, narrative_mode = automatic_live_update
            # 75'之后的普通逐分钟快照统一显示同一个标签；
            # 仅修正周期节点快照的展示名称，不改变触发条件、频率或优先级。
            if (
                minute_val > 75
                and narrative_mode == "LIVE_TICK"
                and "分钟固定节点战况更新" in trigger_reason
            ):
                trigger_reason = f"75分钟后逐分钟战况更新 ({clock_label})"

    lineup_h = calculate_live_lineup_strength(
        starters=box_stats["home_starters"],
        bench=box_stats["home_bench"],
        all_events=all_events,
        side_key="HOME",
        minute=minute_val,
        rotated_count=home_rot["rotated_count"],
        frequent_starters=home_rot.get("frequent_starters"),
        team_rating=(ratings_map or {}).get(home_team),
        frequent_starter_tags=home_rot.get("frequent_starter_tags"),
        prev_strength_index=prev_meta.get("lineup_strength_h"),
        player_profiles=player_profiles,
    )
    lineup_a = calculate_live_lineup_strength(
        starters=box_stats["away_starters"],
        bench=box_stats["away_bench"],
        all_events=all_events,
        side_key="AWAY",
        minute=minute_val,
        rotated_count=away_rot["rotated_count"],
        frequent_starters=away_rot.get("frequent_starters"),
        team_rating=(ratings_map or {}).get(away_team),
        frequent_starter_tags=away_rot.get("frequent_starter_tags"),
        prev_strength_index=prev_meta.get("lineup_strength_a"),
        player_profiles=player_profiles,
    )

    ctrl_h = estimate_leading_team_control_quality(
        is_home_perspective=True,
        hs=home_score,
        as_=away_score,
        stats=box_stats,
        proxy_xg_h=pxg_payload["proxy_xg_h"],
        proxy_xg_a=pxg_payload["proxy_xg_a"],
    )
    ctrl_a = estimate_leading_team_control_quality(
        is_home_perspective=False,
        hs=home_score,
        as_=away_score,
        stats=box_stats,
        proxy_xg_h=pxg_payload["proxy_xg_h"],
        proxy_xg_a=pxg_payload["proxy_xg_a"],
    )

    state_h = classify_match_state(
        is_home_perspective=True,
        minute=minute_val,
        hs=home_score,
        as_=away_score,
        stats=box_stats,
        lineup_report=lineup_h,
        control_report=ctrl_h,
        base_lam_self=base_h,
        base_lam_opp=base_a,
    )
    state_a = classify_match_state(
        is_home_perspective=False,
        minute=minute_val,
        hs=home_score,
        as_=away_score,
        stats=box_stats,
        lineup_report=lineup_a,
        control_report=ctrl_a,
        base_lam_self=base_a,
        base_lam_opp=base_h,
    )

    openness_score, uncertainty_score = estimate_match_openness_and_uncertainty(
        league_slug=league_slug,
        league_cn=league_cn,
        home_team=home_team,
        away_team=away_team,
        home_form=home_form,
        away_form=away_form,
        ratings_map=ratings_map,
        box_stats=box_stats,
        home_rot=home_rot,
        away_rot=away_rot,
        expected_total_goals=base_h + base_a,
    )

    new_subs = [e for e in new_events if e["type"] == "sub"]
    # The live-XI reconstruction below compares the actual on-pitch players
    # against the team's historical core XI. Do not add a second AI scalar:
    # it has no verified player-level data and duplicates the same substitutions.
    cum_sub_h = 1.0
    cum_sub_a = 1.0

    h_mod = float(prev_match.get("ai_home_mod") or 1.0)
    a_mod = float(prev_match.get("ai_away_mod") or 1.0)
    tot_mod = float(prev_match.get("total_goals_mod") or 1.0)
    if box_stats.get("injury_records_present") or box_stats.get("injury_adjustment_applied"):
        # Old narrative scalars may have encoded these injuries before the
        # structured, player-profile-backed modifier existed.
        h_mod = a_mod = tot_mod = 1.0
        box_stats["legacy_ai_mods_reset_for_injury"] = True

    pressure_payload = compute_late_pressure_warning(
        minute=minute_val,
        hs=home_score,
        as_=away_score,
        stats=box_stats,
        prev_meta=prev_meta,
        prev_minute=(int(last_snap.get("minute") or 0) if last_snap else None),
    )

    def calc_snapshot_probs(cur_h_mod: float, cur_a_mod: float, cur_tot_mod: float):
        adj_h = round(base_h * cur_h_mod * cur_tot_mod, 3)
        adj_a = round(base_a * cur_a_mod * cur_tot_mod, 3)

        if norm_status == "SCHEDULED":
            # The base lambda already contains the relative-to-own-XI rotation
            # modifier from match_context.py. Apply only the independent
            # player-profile matchup correction here.
            lineup_abs_log_h = _lineup_absolute_quality_log_rate_adjustment(lineup_h, lineup_a)
            lineup_abs_log_a = _lineup_absolute_quality_log_rate_adjustment(lineup_a, lineup_h)
            adj_h = round(adj_h * math.exp(lineup_abs_log_h), 3)
            adj_a = round(adj_a * math.exp(lineup_abs_log_a), 3)
            calibration = (ratings_map or {}).get("_scoreline_calibration", {})
            league_cal = calibration.get(league_slug) or {}
            if int(league_cal.get("sample_count") or 0) < 20:
                league_cal = calibration.get("__GLOBAL__") or {}
            calibration_n = int(league_cal.get("sample_count") or 0)
            phi_h = league_cal.get("phi_home") if calibration_n >= 20 else None
            phi_a = league_cal.get("phi_away") if calibration_n >= 20 else None
            calibration_weight = min(0.65, calibration_n / (calibration_n + 40.0)) if calibration_n >= 20 else None
            ph, pd, pa, mat, tail = compute_outcome_and_matrix(
                adj_h, adj_a, 0, 0,
                use_dc=False, base_disp=base_disp,
                openness_score=openness_score, uncertainty_score=uncertainty_score,
                is_live=False,
                calibrated_phi_h=phi_h, calibrated_phi_a=phi_a,
                calibrated_weight=calibration_weight,
            )
            ph, pd, pa, mat, tail, probability_calibration = _apply_probability_calibration_to_joint(
                ph, pd, pa, mat, tail,
                (ratings_map or {}).get("_probability_calibrator"),
            )
            tail["probability_calibration"] = probability_calibration
            tail["lineup_absolute_adjustment_log_h"] = round(lineup_abs_log_h, 5)
            tail["lineup_absolute_adjustment_log_a"] = round(lineup_abs_log_a, 5)
            tail["lineup_absolute_attack_index_h"] = lineup_h.absolute_attack_index
            tail["lineup_absolute_attack_index_a"] = lineup_a.absolute_attack_index
            tail["lineup_absolute_defense_index_h"] = lineup_h.absolute_defense_index
            tail["lineup_absolute_defense_index_a"] = lineup_a.absolute_defense_index
            tail["lineup_absolute_attack_confidence_h"] = lineup_h.absolute_attack_confidence
            tail["lineup_absolute_attack_confidence_a"] = lineup_a.absolute_attack_confidence
            tail["lineup_absolute_defense_confidence_h"] = lineup_h.absolute_defense_confidence
            tail["lineup_absolute_defense_confidence_a"] = lineup_a.absolute_defense_confidence
            return adj_h, adj_a, adj_h, adj_a, ph, pd, pa, mat, tail
        elif norm_status == "FINISHED":
            ph = 1.0 if home_score > away_score else 0.0
            pd = 1.0 if home_score == away_score else 0.0
            pa = 1.0 if away_score > home_score else 0.0
            mat = {f"{h}-{a}": (1.0 if (h == home_score and a == away_score) else 0.0) for h in range(8) for a in range(8)}
            h_8p = home_score >= 8
            a_8p = away_score >= 8
            tail = {
                "tail_matrix_0_7": 0.0 if (h_8p or a_8p) else 1.0,
                "tail_home_8plus": 1.0 if (h_8p and not a_8p) else 0.0,
                "tail_away_8plus": 1.0 if (a_8p and not h_8p) else 0.0,
                "tail_joint_8plus": 1.0 if (h_8p and a_8p) else 0.0,
                "tail_other_overflow": 1.0 if (h_8p or a_8p) else 0.0,
                "env_coupling_gamma": 0.0,
                "negbin_r_h": 1.0,
                "negbin_r_a": 1.0,
                "openness_score": openness_score,
                "uncertainty_score": uncertainty_score,
            }
            return adj_h, adj_a, 0.0, 0.0, ph, pd, pa, mat, tail
        else:
            lh_rem, la_rem, extra = compute_dynamic_hazard_lambdas(
                base_lam_h=adj_h,
                base_lam_a=adj_a,
                minute=minute_val,
                hs=home_score,
                as_=away_score,
                stats=box_stats,
                events=all_events,
                lineup_h=lineup_h,
                lineup_a=lineup_a,
                state_h=state_h,
                state_a=state_a,
                proxy_xg_h=pxg_payload["proxy_xg_h"],
                proxy_xg_a=pxg_payload["proxy_xg_a"],
                substitution_mod_h=cum_sub_h,
                substitution_mod_a=cum_sub_a,
                bayes_attack_mod_h=bayes_attack_mod_h,
                bayes_attack_mod_a=bayes_attack_mod_a,
                pressure_warning_h=pressure_payload["pressure_warning_h"],
                pressure_warning_a=pressure_payload["pressure_warning_a"],
            )
            extra["bench_mod_h"] = 1.0
            extra["bench_mod_a"] = 1.0
            extra["substitution_model"] = "live_xi_reconstruction_v2"
            extra["substitution_ai_scalar_applied"] = False
            extra["lineup_attack_index_h"] = round(lineup_h.attack_index, 4)
            extra["lineup_attack_index_a"] = round(lineup_a.attack_index, 4)
            extra["lineup_defense_index_h"] = round(lineup_h.defense_index, 4)
            extra["lineup_defense_index_a"] = round(lineup_a.defense_index, 4)
            extra["lineup_rate_adjustment_log_h"] = round(_lineup_log_rate_adjustment(lineup_h, lineup_a), 5)
            extra["lineup_rate_adjustment_log_a"] = round(_lineup_log_rate_adjustment(lineup_a, lineup_h), 5)
            extra["lineup_confidence_h"] = lineup_h.confidence
            extra["lineup_confidence_a"] = lineup_a.confidence
            # The full distribution is consumed here; do not duplicate it inside every persisted snapshot.
            scoreline_distribution = extra.pop("scoreline_distribution", None) or {}
            if scoreline_distribution:
                ph, pd, pa, mat, tail = compute_outcome_from_live_scoreline_distribution(
                    scoreline_distribution
                )
            else:
                # Backward-compatible fallback for snapshots lacking joint scoreline states.
                ph, pd, pa, mat, tail = compute_outcome_and_matrix(
                    lh_rem, la_rem, home_score, away_score,
                    use_dc=False, base_disp=base_disp,
                    openness_score=openness_score, uncertainty_score=uncertainty_score,
                    is_live=True,
                )
            merged_extra = dict(extra)
            merged_extra.update(tail)
            return adj_h, adj_a, lh_rem, la_rem, ph, pd, pa, mat, merged_extra

    adj_h, adj_a, lam_h, lam_a, p_h, p_d, p_a, score_matrix, live_extra = calc_snapshot_probs(h_mod, a_mod, tot_mod)

    ai_analysis_text, ai_short_summary, ai_sub_comment, ai_mods, ai_status = await generate_narrative_analysis_with_ai(
        client=client,
        mode=narrative_mode,
        league_cn=league_cn,
        home_team=home_team,
        away_team=away_team,
        match_date_str=match_date,
        stage_label=trigger_reason,
        clock_label=clock_label,
        home_score=home_score,
        away_score=away_score,
        box_stats=box_stats,
        all_events=all_events,
        new_events=new_events,
        prev_snap=last_snap,
        all_match_snaps=match_snaps,
        curr_probs=(p_h, p_d, p_a),
        home_rot=home_rot,
        away_rot=away_rot,
        cur_mods=(h_mod, a_mod, tot_mod),
        home_form=home_form,
        away_form=away_form,
        state_h=state_h,
        state_a=state_a,
    )

    mods_updated = False
    # Do not apply a second un-auditable LLM scalar when structured injury
    # losses have already modified prematch lambda; retain the narrative text.
    if box_stats.get("injury_records_present") or box_stats.get("injury_adjustment_applied"):
        ai_mods = {}
        box_stats["injury_ai_mods_suppressed"] = True
    # Official XI and local lineup-strength logic already account for confirmed starters.
    # Do not let a second AI opinion apply the same lineup information again.
    if ai_mods and narrative_mode in ("PREMATCH_INITIAL", "PREMATCH_6H", "PREMATCH_INTEL"):
        if "home_mod" in ai_mods:
            h_mod = ai_mods["home_mod"]
            mods_updated = True
        if "away_mod" in ai_mods:
            a_mod = ai_mods["away_mod"]
            mods_updated = True
        if "total_goals_mod" in ai_mods:
            tot_mod = ai_mods["total_goals_mod"]
            mods_updated = True

        if mods_updated:
            adj_h, adj_a, lam_h, lam_a, p_h, p_d, p_a, score_matrix, live_extra = calc_snapshot_probs(h_mod, a_mod, tot_mod)

    xg_ou_payload = build_xg_and_ou_payload(
        norm_status=norm_status,
        minute_val=minute_val,
        home_score=home_score,
        away_score=away_score,
        adj_h=adj_h,
        adj_a=adj_a,
        lam_h_rem=lam_h,
        lam_a_rem=lam_a,
        base_disp=base_disp,
        openness_score=openness_score,
        uncertainty_score=uncertainty_score,
    )

    if norm_status == "SCHEDULED":
        if narrative_mode == "LINEUP":
            event_desc = "官方首发与替补名单正式公布"
        elif narrative_mode == "PREMATCH_CYCLE":
            event_desc = "赛前每6小时周期情报更新"
        elif narrative_mode == "PREMATCH_6H":
            event_desc = "赛前6小时伤停与最新情报校准"
        elif narrative_mode == "PREMATCH_INTEL":
            event_desc = "赛前伤停动态与备战情报校准"
        else:
            event_desc = "赛前初盘基本面与伤停建档"
    elif norm_status == "FINISHED":
        event_desc = f"全场比赛结束，终场比分 {home_score} - {away_score}"
    else:
        event_desc = (
            " ｜ ".join(e["text_cn"] for e in new_events)
            if new_events
            else f"{clock_label} 实时战况与局面观察"
        )

    rationale_desc = (
        f"{clock_label} 比分 {home_score}-{away_score} · "
        f"主胜 {p_h*100:.1f}% / 平局 {p_d*100:.1f}% / 客胜 {p_a*100:.1f}%"
    )

    # Only scheduled fixtures receive a pre-match scenario score. Live and
    # finished score matrices retain their existing meaning and presentation.
    realistic_score_pick = None
    if norm_status == "SCHEDULED":
        realistic_score_pick = select_realistic_score(
            score_matrix=score_matrix,
            lam_h=lam_h,
            lam_a=lam_a,
            prob_home=p_h,
            prob_draw=p_d,
            prob_away=p_a,
            home_team=home_team,
            away_team=away_team,
            tail_summary=live_extra,
            home_form=home_form,
            away_form=away_form,
            lineup_home=asdict(lineup_h),
            lineup_away=asdict(lineup_a),
            lineup_confirmed=bool(box_stats.get("lineup_confirmed")),
            openness_score=openness_score,
            uncertainty_score=uncertainty_score,
        )

    # 仅在本次确实由固定15分钟节点触发时，才将该节点标记为完成。
    # 其他滚球事件快照只继承完成记录，不会提前占用周期节点。
    if (
        narrative_mode == "LIVE_TICK"
        and due_periodic_node is not None
        and trigger_reason.startswith(f"{due_periodic_node}分钟固定节点战况更新")
    ):
        completed_periodic_nodes.add(due_periodic_node)
    if narrative_mode == "HALFTIME":
        # The halftime report is the canonical 45-minute checkpoint.
        # Do not emit a second, generic 45' periodic snapshot during the pause.
        completed_periodic_nodes.add(45)
    meta_payload: Dict[str, Any] = {
        "completed_periodic_nodes": sorted(completed_periodic_nodes),
        "is_manual_force": bool(is_manual_force),
        "ai_status": ai_status,
        "clock_label": clock_label,
        "narrative_mode": narrative_mode,
        "comp_kind": comp_prof["kind"],
        "lam_h": lam_h,
        "lam_a": lam_a,
        "lam_total": round(lam_h + lam_a, 3),
        "realistic_score": realistic_score_pick,
        "neutral_site": neutral_site,
        "venue_advantage_side": venue_advantage_side,
        "venue_name": venue_name,
        "opponent_matchup": ((ratings_map or {}).get("_matchup_context_by_match") or {}).get(str(match_id), {}),
        "prob_home_zero_goals": live_extra.get("prob_home_zero_goals"),
        "prob_away_zero_goals": live_extra.get("prob_away_zero_goals"),
        "derived_process_features": derive_match_process_features(box_stats),
        "comeback_momentum": live_extra.get("comeback_momentum"),
        "home_score": home_score,
        "away_score": away_score,
        "ai_home_mod": h_mod,
        "ai_away_mod": a_mod,
        "total_goals_mod": tot_mod,
        "lineup_confirmed": box_stats["lineup_confirmed"],
        "home_starters": box_stats["home_starters"],
        "away_starters": box_stats["away_starters"],
        "home_bench": box_stats["home_bench"],
        "away_bench": box_stats["away_bench"],
        "home_prematch_lineup_context": ((ratings_map or {}).get("_matchup_context_by_match") or {}).get(str(match_id), {}).get("pre_match_context", {}).get("home_lineup_context", {}),
        "away_prematch_lineup_context": ((ratings_map or {}).get("_matchup_context_by_match") or {}).get(str(match_id), {}).get("pre_match_context", {}).get("away_lineup_context", {}),
        "home_recent_lines": home_form.get("recent_lines", []),
        "away_recent_lines": away_form.get("recent_lines", []),
        "home_rotation_count": home_rot["rotated_count"],
        "away_rotation_count": away_rot["rotated_count"],
        "home_prev_opponent": home_rot["prev_opponent"],
        "away_prev_opponent": away_rot["prev_opponent"],
        "home_in_players": home_rot["in_players"],
        "away_in_players": away_rot["in_players"],
        "home_out_players": home_rot["out_players"],
        "away_out_players": away_rot["out_players"],
        "poss_h": box_stats["poss_h"],
        "poss_a": box_stats["poss_a"],
        "shots_h": box_stats["shots_h"],
        "shots_a": box_stats["shots_a"],
        "sot_h": box_stats["sot_h"],
        "sot_a": box_stats["sot_a"],
        "corners_h": box_stats["corners_h"],
        "corners_a": box_stats["corners_a"],
        "saves_h": box_stats["saves_h"],
        "saves_a": box_stats["saves_a"],
        "fouls_h": box_stats["fouls_h"],
        "fouls_a": box_stats["fouls_a"],
        "yellow_h": box_stats["yellow_h"],
        "yellow_a": box_stats["yellow_a"],
        "red_h": box_stats["red_h"],
        "red_a": box_stats["red_a"],
        "offsides_h": box_stats["offsides_h"],
        "offsides_a": box_stats["offsides_a"],
        "seen_event_uids": current_seen_uids,
        "new_events": new_events,
        "event_desc": event_desc,
        "ai_analysis": ai_analysis_text,
        "ai_short_summary": ai_short_summary,
        "ai_sub_comment": ai_sub_comment or prev_meta.get("ai_sub_comment", ""),
        "rationale_desc": rationale_desc,
        "flags": ["manual_force" if is_manual_force else "ok"],
    }
    if norm_status == "FINISHED":
        player_performances = box_stats.get("player_match_performances") or {}
        meta_payload["player_match_performances"] = player_performances
        meta_payload["player_performance_status"] = (
            "collected" if player_performances else "no_player_rows"
        )
        meta_payload["player_performance_source"] = (
            "ESPN_summary_boxscore.players" if player_performances else None
        )
        meta_payload["player_performance_collected_at"] = now_utc.isoformat()
    # Model-version refreshes need their own idempotency key. Reusing the
    # ordinary six-hour cycle key can collide with a valid snapshot from the
    # previous model version and silently leave the old probabilities active.
    if force_prematch_refresh and not is_manual_force:
        meta_payload["auto_dedupe_key"] = f"prematch_model_refresh:{ELO_VERSION}"
    # Stable keys make the other automatic prematch snapshots idempotent.
    elif not is_manual_force:
        if narrative_mode == "PREMATCH_INITIAL":
            meta_payload["auto_dedupe_key"] = "prematch_initial"
        elif narrative_mode == "PREMATCH_6H":
            meta_payload["auto_dedupe_key"] = "prematch_6h_window"
        elif narrative_mode == "LINEUP":
            meta_payload["auto_dedupe_key"] = "prematch_lineup"
        elif narrative_mode == "PREMATCH_CYCLE":
            # Anchor cycle numbers to the first automatic prematch snapshot,
            # not to kickoff-time buckets. The scheduler triggers six hours after
            # the previous snapshot; kickoff-anchored buckets can still be the
            # same at that instant and falsely suppress a valid refresh.
            initial_prematch_at = None
            for _prematch_snap in prematch_auto_snaps:
                _prematch_meta = get_snap_meta(_prematch_snap)
                if (
                    _prematch_meta.get("narrative_mode") == "PREMATCH_INITIAL"
                    or "赛前初盘" in str(_prematch_snap.get("stage_label") or "")
                ):
                    initial_prematch_at = _parse_iso_utc(
                        str(_prematch_snap.get("created_at") or "")
                    )
                    if initial_prematch_at is not None:
                        break
            if initial_prematch_at is None:
                initial_prematch_at = latest_prematch_at or now_utc
            cycle_index = max(
                1, int(max(0.0, (now_utc - initial_prematch_at).total_seconds()) // (6 * 3600))
            )
            # v2 deliberately avoids collisions with legacy kickoff-bucket keys.
            meta_payload["auto_dedupe_key"] = f"prematch_cycle_v2:{cycle_index}"
        elif narrative_mode == "HALFTIME":
            # One automatic halftime report per match, protected across workers/restarts.
            meta_payload["auto_dedupe_key"] = "halftime"
        elif narrative_mode == "FULLTIME":
            # One automatic post-match report per match, protected by the existing
            # prediction_snapshots_auto_dedupe_key_uidx across workers/restarts.
            meta_payload["auto_dedupe_key"] = "postmatch_fulltime"
    meta_payload.update(pxg_payload)
    meta_payload.update(bayes_creation_payload)
    meta_payload.update(pressure_payload)
    meta_payload.update(live_extra)
    meta_payload.update(xg_ou_payload)

    top_scores_payload = dict(score_matrix)
    top_scores_payload["_dfis_meta"] = meta_payload

    snap_row = {
        "match_id": match_id,
        "stage_label": trigger_reason,
        "minute": minute_val,
        "prob_home": p_h,
        "prob_draw": p_d,
        "prob_away": p_a,
        "top_scores": top_scores_payload,
        "created_at": now_utc.isoformat(),
    }

    # Keep every persisted field unchanged, but combine the clock anchor and
    # prediction state into one PATCH for full updates to reduce disk I/O.
    patch_body: Dict[str, Any] = {
        **clock_patch,
        "ai_home_mod": h_mod,
        "ai_away_mod": a_mod,
        "total_goals_mod": tot_mod,
    }
    if narrative_mode in ("PREMATCH_INITIAL", "PREMATCH_6H", "PREMATCH_CYCLE", "PREMATCH_INTEL", "LINEUP", "HALFTIME", "FULLTIME") or not prev_match.get("ai_summary") or is_manual_force:
        patch_body["ai_summary"] = ai_analysis_text
    # Compact scheduler controls: force refreshes do not reset the automatic six-hour cadence.
    if not is_manual_force:
        patch_body["last_pred_at"] = now_utc.isoformat()
    patch_body["lineup_confirmed"] = bool(box_stats.get("lineup_confirmed"))
    if advancing_side:
        patch_body["advancing_side"] = advancing_side

    snapshot_response = await client.post(
        f"{SUPABASE_URL}/rest/v1/prediction_snapshots",
        headers=supa_headers(),
        json=snap_row,
    )
    if (
        snapshot_response.status_code == 409
        and "prediction_snapshots_auto_dedupe_key_uidx" in snapshot_response.text
    ):
        if force_prematch_refresh:
            print(
                f"[DFIS_MODEL_VERSION_REFRESH_ALREADY_PERSISTED] {match_id}",
                flush=True,
            )
            return {"match_id": match_id, "model_refresh_deduped": True}
        print(f"[PREMATCH_DEDUPE] duplicate automatic snapshot suppressed for {match_id}", flush=True)
        return None
    ensure_successful_writes((("prediction_snapshots insert", snapshot_response),), match_id)

    # Update the match summary only after this worker has actually won the
    # snapshot insert. A dedupe loser must not overwrite the winner's summary.
    match_response = await client.patch(
        f"{SUPABASE_URL}/rest/v1/matches_history?match_id=eq.{match_id}",
        headers=supa_headers(),
        json=patch_body,
    )
    ensure_successful_writes((("matches_history patch", match_response),), match_id)

    prev_match.update(patch_body)
    prev_match.update({
        "match_date": match_date,
        "status": norm_status,
        "home_score": home_score,
        "away_score": away_score,
        "advancing_side": advancing_side or prev_match.get("advancing_side"),
        "home_team": home_team,
        "away_team": away_team,
        "league": league_cn,
    })

    if match_id not in existing_snaps:
        existing_snaps[match_id] = []
    existing_snaps[match_id].append(snap_row)

    learned_summary = None
    if norm_status == "FINISHED" and ratings_map is not None:
        prev_match["status"] = "FINISHED"
        prev_match["home_score"] = home_score
        prev_match["away_score"] = away_score
        all_match_snaps_updated = list(match_snaps) + [snap_row]
        learned_summary = await persist_learned_match(client, prev_match, all_match_snaps_updated, ratings_map)

    return {
        "match_id": match_id,
        "match": f"{home_team} vs {away_team}",
        "mode": narrative_mode,
        "comp_kind": comp_prof["kind"],
        "stage": trigger_reason,
        "clock": clock_label,
        "ai_status": ai_status,
        "is_manual_force": is_manual_force,
        "prob_home": p_h,
        "prob_draw": p_d,
        "prob_away": p_a,
        "ai_home_mod": h_mod,
        "ai_away_mod": a_mod,
        "xg_total": xg_ou_payload["xg_total"],
        "rem_xg_total": xg_ou_payload["rem_xg_total"],
        "proxy_xg_h": pxg_payload["proxy_xg_h"],
        "proxy_xg_a": pxg_payload["proxy_xg_a"],
        "lineup_strength_h": lineup_h.strength_index,
        "lineup_strength_a": lineup_a.strength_index,
        "state_tags_h": state_h.tags,
        "state_tags_a": state_a.tags,
        "spd_h": state_h.spd,
        "spd_a": state_a.spd,
        "over_2_5": xg_ou_payload["over_under"]["over_2_5"],
        "btts_yes": xg_ou_payload["btts"]["yes"],
        "openness_score": openness_score,
        "uncertainty_score": uncertainty_score,
        "derived_process_features": derive_match_process_features(box_stats),
        "learned_update": learned_summary,
        "short_summary": ai_short_summary,
    }


def _team_names_match(db_home: str, db_away: str, ev: Dict[str, Any]) -> bool:
    comps = ev.get("competitions") or []
    if not comps:
        return False
    competitors = comps[0].get("competitors") or []
    if len(competitors) < 2:
        return False
    h_obj = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
    a_obj = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])
    h_name = str((h_obj.get("team") or {}).get("displayName") or "").lower()
    a_name = str((a_obj.get("team") or {}).get("displayName") or "").lower()
    dh = (db_home or "").lower().strip()
    da = (db_away or "").lower().strip()
    if not dh or not da or not h_name or not a_name:
        return False
    return (dh in h_name or h_name in dh) and (da in a_name or a_name in da)


def _build_synthetic_event_from_db(db_row: Dict[str, Any], now_utc: datetime) -> Dict[str, Any]:
    raw_id = str(db_row.get("match_id") or "").replace("espn_", "").strip()
    st = str(db_row.get("status") or "SCHEDULED").upper()
    if st == "FINISHED":
        state_str, detail_str = "post", "STATUS_FINAL"
    elif st == "PAUSED":
        state_str, detail_str = "in", "STATUS_HALFTIME"
    elif st == "IN_PLAY":
        state_str, detail_str = "in", "STATUS_IN_PROGRESS"
    else:
        state_str, detail_str = "pre", "STATUS_SCHEDULED"

    return {
        "id": raw_id,
        "date": db_row.get("match_date") or now_utc.isoformat(),
        "competitions": [
            {
                "date": db_row.get("match_date") or now_utc.isoformat(),
                "status": {"type": {"state": state_str, "name": detail_str}},
                "competitors": [
                    {
                        "homeAway": "home",
                        "score": str(db_row.get("home_score") or 0),
                        "team": {"id": "", "displayName": db_row.get("home_team") or "主队"},
                    },
                    {
                        "homeAway": "away",
                        "score": str(db_row.get("away_score") or 0),
                        "team": {"id": "", "displayName": db_row.get("away_team") or "客队"},
                    },
                ],
            }
        ],
    }


@app.get("/")
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "DFIS Narrative Engine V3.8.0-opponent-matchup-diagnostics",
        "ai_enabled": bool(GEMINI_API_KEY),
        "primary_model": GEMINI_PRIMARY_MODEL,
        "time": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/evaluate-backtest")
@app.post("/evaluate-backtest")
async def evaluate_backtest():
    if not SUPABASE_URL or not SUPABASE_KEY:
        return {"status": "error", "error": "Missing SUPABASE_URL or SUPABASE_SERVICE_KEY"}

    async with httpx.AsyncClient(timeout=60.0) as client:
        existing_matches, existing_snaps, _ = await fetch_existing_data(client)

    finished_matches = [
        m for m in existing_matches.values()
        if m.get("status") == "FINISHED"
    ]

    brier_list: List[float] = []
    brier_standard_list: List[float] = []
    logloss_list: List[float] = []
    mae_list: List[float] = []
    comeback_brier_list: List[float] = []
    sub_impact_deltas: List[float] = []
    special_trailing_after_rot: List[Dict[str, Any]] = []
    calib_buckets: Dict[str, List[Tuple[float, float]]] = {
        "0-20%": [], "20-40%": [], "40-60%": [], "60-80%": [], "80-100%": []
    }
    outcome_calib: Dict[str, Dict[str, List[Tuple[float, float]]]] = {
        outcome: {bucket: [] for bucket in calib_buckets}
        for outcome in ("home", "draw", "away")
    }

    for m in finished_matches:
        snaps = existing_snaps.get(m["match_id"]) or []
        auto_snaps = get_auto_snapshots(snaps)
        kickoff_raw = m.get("match_date")
        try:
            kickoff_dt = datetime.fromisoformat(str(kickoff_raw).replace("Z", "+00:00"))
            if kickoff_dt.tzinfo is None:
                kickoff_dt = kickoff_dt.replace(tzinfo=timezone.utc)
            kickoff_dt = kickoff_dt.astimezone(timezone.utc)
        except (TypeError, ValueError):
            kickoff_dt = None

        prematch_snaps = [
            s for s in auto_snaps
            if kickoff_dt is not None
            and int(s.get("minute") or 0) == 0
            and any(k in str(s.get("stage_label") or "") for k in ("赛前", "初盘", "首发", "6小时"))
            and s.get("created_at")
            and _parse_iso_utc(s.get("created_at")) < kickoff_dt
        ]
        if not prematch_snaps:
            continue

        hs = int(m.get("home_score") or 0)
        as_ = int(m.get("away_score") or 0)
        y_h = 1.0 if hs > as_ else 0.0
        y_d = 1.0 if hs == as_ else 0.0
        y_a = 1.0 if as_ > hs else 0.0

        first_snap = prematch_snaps[-1]
        comeback_scored_for_match = False
        raw_probs = [
            clamp(float(first_snap.get("prob_home") or 0.0), 1e-6, 1.0),
            clamp(float(first_snap.get("prob_draw") or 0.0), 1e-6, 1.0),
            clamp(float(first_snap.get("prob_away") or 0.0), 1e-6, 1.0),
        ]
        prob_sum = sum(raw_probs)
        ph, pd, pa = [p / prob_sum for p in raw_probs]

        # Keep the existing mean-per-class scale for API compatibility; also expose standard multiclass sum (0 to 2).
        brier_standard = (ph - y_h) ** 2 + (pd - y_d) ** 2 + (pa - y_a) ** 2
        brier_list.append(brier_standard / 3.0)
        brier_standard_list.append(brier_standard)

        actual_p = ph if y_h == 1.0 else (pd if y_d == 1.0 else pa)
        logloss_list.append(-math.log(clamp(actual_p, 1e-6, 1.0)))

        meta0 = get_snap_meta(first_snap)
        pred_tot = float(meta0.get("lam_total") or (float(meta0.get("lam_h") or 1.4) + float(meta0.get("lam_a") or 1.2)))
        mae_list.append(abs(pred_tot - float(hs + as_)))

        for outcome, p_val, y_val in (("home", ph, y_h), ("draw", pd, y_d), ("away", pa, y_a)):
            pct = p_val * 100.0
            if pct < 20:
                b_key = "0-20%"
            elif pct < 40:
                b_key = "20-40%"
            elif pct < 60:
                b_key = "40-60%"
            elif pct < 80:
                b_key = "60-80%"
            else:
                b_key = "80-100%"
            calib_buckets[b_key].append((p_val, y_val))
            outcome_calib[outcome][b_key].append((p_val, y_val))

        for idx, s in enumerate(auto_snaps):
            s_min = int(s.get("minute") or 0)
            s_meta = get_snap_meta(s)
            s_ph = float(s.get("prob_home") or 0.0)
            s_pa = float(s.get("prob_away") or 0.0)

            live_h = s_meta.get("home_score")
            live_a = s_meta.get("away_score")
            if not comeback_scored_for_match and s_min >= 30 and live_h is not None and live_a is not None:
                live_diff = int(live_h) - int(live_a)
                if live_diff < 0:
                    # 主队当时落后：评分主队最终是否反超获胜的概率。
                    comeback_brier_list.append((s_ph - (1.0 if hs > as_ else 0.0)) ** 2)
                    comeback_scored_for_match = True
                elif live_diff > 0:
                    # 客队当时落后：评分客队最终是否反超获胜的概率。
                    comeback_brier_list.append((s_pa - (1.0 if as_ > hs else 0.0)) ** 2)
                    comeback_scored_for_match = True

            if idx > 0 and (s_meta.get("new_events") or []):
                has_sub = any(ev.get("type") == "sub" for ev in (s_meta.get("new_events") or []))
                if has_sub:
                    prev_s = auto_snaps[idx - 1]
                    prev_err = ((float(prev_s.get("prob_home") or 0) - y_h) ** 2 + (float(prev_s.get("prob_away") or 0) - y_a) ** 2) / 2.0
                    curr_err = ((s_ph - y_h) ** 2 + (s_pa - y_a) ** 2) / 2.0
                    # 仅为相邻快照误差变化，不代表换人的因果效果。
                    sub_impact_deltas.append(round(prev_err - curr_err, 5))

            rot_h = int(s_meta.get("home_rotation_count") or 0)
            rot_a = int(s_meta.get("away_rotation_count") or 0)
            if s_min >= 45 and live_h is not None and live_a is not None:
                live_diff = int(live_h) - int(live_a)
                home_prematch = ph
                away_prematch = pa
                if rot_h >= 4 and live_diff < 0 and home_prematch > away_prematch:
                    special_trailing_after_rot.append({
                        "match_id": m["match_id"],
                        "match": f"{m.get('home_team')} vs {m.get('away_team')}",
                        "live_score": f"{live_h}-{live_a}",
                        "final_score": f"{hs}-{as_}",
                        "side": "HOME",
                        "minute": s_min,
                        "home_won_or_drew": hs >= as_,
                    })
                elif rot_a >= 4 and live_diff > 0 and away_prematch > home_prematch:
                    special_trailing_after_rot.append({
                        "match_id": m["match_id"],
                        "match": f"{m.get('home_team')} vs {m.get('away_team')}",
                        "live_score": f"{live_h}-{live_a}",
                        "final_score": f"{hs}-{as_}",
                        "side": "AWAY",
                        "minute": s_min,
                        "away_won_or_drew": as_ >= hs,
                    })

    calibration_summary = {
        k: {
            "count": len(v),
            "avg_pred": round(sum(x[0] for x in v) / len(v), 3) if v else None,
            "actual_freq": round(sum(x[1] for x in v) / len(v), 3) if v else None,
        }
        for k, v in calib_buckets.items()
    }
    calibration_by_outcome = {
        outcome: {
            bucket: {
                "count": len(values),
                "avg_pred": round(sum(x[0] for x in values) / len(values), 3) if values else None,
                "actual_freq": round(sum(x[1] for x in values) / len(values), 3) if values else None,
            }
            for bucket, values in buckets.items()
        }
        for outcome, buckets in outcome_calib.items()
    }

    return {
        "status": "ok",
        "evaluated_finished_matches": len(brier_list),
        "brier_score": round(sum(brier_list) / len(brier_list), 4) if brier_list else None,
        "brier_score_standard": round(sum(brier_standard_list) / len(brier_standard_list), 4) if brier_standard_list else None,
        "log_loss": round(sum(logloss_list) / len(logloss_list), 4) if logloss_list else None,
        "goal_mae": round(sum(mae_list) / len(mae_list), 4) if mae_list else None,
        "comeback_brier": round(sum(comeback_brier_list) / len(comeback_brier_list), 4) if comeback_brier_list else None,
        "substitution_impact_avg_error_reduction": round(sum(sub_impact_deltas) / len(sub_impact_deltas), 5) if sub_impact_deltas else None,
        "calibration": calibration_summary,
        "calibration_by_outcome": calibration_by_outcome,
        "comeback_brier_sample_count": len(comeback_brier_list),
        "substitution_metric_note": "相邻快照误差变化，仅作描述性诊断，不代表换人的因果影响",
        "Strong_Team_Trailing_After_Rotation": {
            "count": len(special_trailing_after_rot),
            "samples": special_trailing_after_rot[:20],
        },
    }


@app.get("/evaluate-opponent-matchup")
async def evaluate_opponent_matchup():
    """Compare archived pre-match baseline lambdas with the saved matchup overlay."""
    if not SUPABASE_URL or not SUPABASE_KEY:
        return {"status": "error", "error": "Missing SUPABASE_URL or SUPABASE_SERVICE_KEY"}

    async with httpx.AsyncClient(timeout=90.0) as client:
        epoch_resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/dfis_learning_control?select=*&singleton=eq.true&limit=1",
            headers=supa_headers(),
        )
        if epoch_resp.status_code != 200 or not epoch_resp.json():
            return {
                "status": "unavailable",
                "reason": "learning_epoch_not_configured",
                "evaluated_matches": 0,
            }
        learning_started_at = (
            epoch_resp.json()[0].get("ml_training_started_at")
            or epoch_resp.json()[0].get("learning_started_at")
        )
        if not learning_started_at:
            return {
                "status": "unavailable",
                "reason": "learning_epoch_not_configured",
                "evaluated_matches": 0,
            }

        archive_rows: List[Dict[str, Any]] = []
        page_size = 1000
        max_pages = 10
        for page in range(max_pages):
            offset = page * page_size
            archive_url = (
                f"{SUPABASE_URL}/rest/v1/match_feature_archive"
                f"?select=match_id,match_date,league,feature_data"
                f"&match_date=gte.{urllib.parse.quote(str(learning_started_at), safe='')}"
                f"&order=match_date.asc&limit={page_size}&offset={offset}"
            )
            response = await client.get(archive_url, headers=supa_headers())
            if response.status_code != 200:
                return {
                    "status": "error",
                    "error": "Could not read match_feature_archive",
                    "http_status": response.status_code,
                    "detail": response.text[:500],
                }
            page_rows = response.json()
            archive_rows.extend(page_rows)
            if len(page_rows) < page_size:
                break

    result = evaluate_opponent_matchup_rows(archive_rows)
    result["ml_training_started_at"] = learning_started_at
    result["archive_rows_scanned"] = len(archive_rows)
    result["scan_limit"] = page_size * max_pages
    result["scan_limit_reached"] = len(archive_rows) >= page_size * max_pages
    return result


@app.get("/probability-backtest")
async def probability_backtest():
    """Evaluate only immutable, versioned pre-match forecasts against final results."""
    if not SUPABASE_URL or not SUPABASE_KEY:
        return {"status": "error", "error": "Missing SUPABASE_URL or SUPABASE_SERVICE_KEY"}
    async with httpx.AsyncClient(timeout=90.0) as client:
        archive_rows = []
        page_size = 1000
        for page in range(10):
            response = await client.get(
                f"{SUPABASE_URL}/rest/v1/match_feature_archive"
                f"?select=match_id,match_date,league,feature_data"
                f"&order=match_date.asc&limit={page_size}&offset={page * page_size}",
                headers=supa_headers(),
            )
            if response.status_code != 200:
                return {
                    "status": "error",
                    "error": "Could not read match_feature_archive",
                    "http_status": response.status_code,
                    "detail": response.text[:500],
                }
            page_rows = response.json()
            archive_rows.extend(page_rows)
            if len(page_rows) < page_size:
                break
        result = evaluate_probability_archive(archive_rows)
        result["archive_rows_scanned"] = len(archive_rows)
    result["status"] = "ok"
    result["probability_model_version"] = "DFIS-NB-env-mixture-v3-gamma-coupling-form-defence-baseline"
    result["note"] = "Only completed matches with a saved pre-match forecast from this probability model are evaluated."
    return result


@app.get("/ml-status")
async def ml_status():
    if not SUPABASE_URL or not SUPABASE_KEY:
        return {"status": "error", "error": "Missing SUPABASE_URL or SUPABASE_SERVICE_KEY"}
    async with httpx.AsyncClient(timeout=90.0) as client:
        _, _, ratings_map = await fetch_existing_data(client)
    model = ratings_map.get("_ml_model") or {}
    return {
        "status": "ok",
        "learning_epoch_started_at": ratings_map.get("_rating_learning_started_at"),
        "rating_learning_started_at": ratings_map.get("_rating_learning_started_at"),
        "ml_training_started_at": ratings_map.get("_ml_training_started_at"),
        "learning_epoch_configured": bool(ratings_map.get("_rating_learning_started_at")),
        "rated_teams": sum(1 for k, v in ratings_map.items() if not str(k).startswith("_") and isinstance(v, dict)),
        "ml": {
            "enabled": bool(model.get("enabled")),
            "version": model.get("version"),
            "sample_count": model.get("sample_count", 0),
            "validation_count": model.get("validation_count", 0),
            "reason": model.get("reason"),
            "validation_improvement": model.get("validation_improvement"),
            "trained_through": model.get("trained_through"),
            "features": model.get("features", []),
        },
        "ml_role": "bounded_pre_match_lambda_residual_only",
        "team_ratings_modified_by_ml": False,
    }


async def _learn_bootstrap_impl():
    if not SUPABASE_URL or not SUPABASE_KEY:
        return {"status": "error", "error": "Missing SUPABASE_URL or SUPABASE_SERVICE_KEY"}

    async with httpx.AsyncClient(timeout=90.0) as client:
        existing_matches, existing_snaps, ratings_map = await fetch_existing_data(client, use_cache=True)

        learning_start_at = ratings_map.get("_rating_learning_started_at")
        epoch_dt = _parse_iso_utc(learning_start_at) if learning_start_at else None
        finished_matches = sorted(
            [
                m for m in existing_matches.values()
                if epoch_dt is not None
                and m.get("status") == "FINISHED"
                and epoch_dt is not None
                and _parse_iso_utc(str(m.get("match_date") or "")) >= epoch_dt
            ],
            key=lambda x: str(x.get("match_date") or ""),
        )
        archive_logs: List[Dict[str, Any]] = []
        for finished in finished_matches:
            archive_result = await persist_match_feature_archive(
                client, finished, existing_snaps.get(finished["match_id"]) or [], ratings_map
            )
            if archive_result:
                archive_logs.append(archive_result)

        unlearned_finished = [m for m in finished_matches if not m.get("is_learned")]
        learned_logs: List[Dict[str, Any]] = []
        for m_row in unlearned_finished:
            snaps = existing_snaps.get(m_row["match_id"]) or []
            res = await persist_learned_match(client, m_row, snaps, ratings_map)
            if res:
                learned_logs.append(res)

    successful_learnings = [x for x in learned_logs if x.get("status") == "learned"]
    failed_learnings = [x for x in learned_logs if x.get("status") == "error"]
    retry_learnings = [x for x in learned_logs if x.get("status") == "retry"]
    already_learned = [x for x in learned_logs if x.get("status") == "already_learned"]

    return {
        "status": "ok",
        "newly_learned_count": len(successful_learnings),
        "failed_learning_count": len(failed_learnings),
        "retry_learning_count": len(retry_learnings),
        "already_learned_count": len(already_learned),
        "archived_finished_matches": sum(1 for x in archive_logs if x.get("archived")),
        "archive_errors": [x for x in archive_logs if not x.get("archived")],
        "total_teams_in_ratings": len(ratings_map),
        "details": learned_logs,
    }


@app.get("/learn-bootstrap")
@app.post("/learn-bootstrap")
async def learn_bootstrap():
    return await _match_update_gate.run_manual(_learn_bootstrap_impl)


async def _force_match_update_impl(
    match_id: str,
    mode: Optional[str] = Query(
        default="AUTO",
        description="AUTO / PREMATCH_INITIAL / PREMATCH_6H / PREMATCH_INTEL / LINEUP / HALFTIME / FULLTIME / LIVE_TICK",
    ),
):
    now_utc = datetime.now(timezone.utc)
    if not SUPABASE_URL or not SUPABASE_KEY:
        return {"status": "error", "error": "Missing SUPABASE_URL or SUPABASE_SERVICE_KEY"}

    clean_req_id = match_id.strip()
    raw_target_id = clean_req_id.replace("espn_", "").strip()

    async with httpx.AsyncClient(timeout=90.0) as client:
        existing_matches, existing_snaps, ratings_map = await fetch_existing_data(client, use_cache=True)

        db_row: Optional[Dict[str, Any]] = None
        for candidate_id in dict.fromkeys([clean_req_id, f"espn_{raw_target_id}", raw_target_id]):
            if candidate_id in existing_matches:
                db_row = existing_matches[candidate_id]
                break

        if not db_row:
            for candidate_id in dict.fromkeys([clean_req_id, f"espn_{raw_target_id}", raw_target_id]):
                q_res = await client.get(
                    f"{SUPABASE_URL}/rest/v1/matches_history?match_id=eq.{candidate_id}&limit=1",
                    headers=supa_headers(),
                )
                if q_res.status_code == 200 and q_res.json():
                    db_row = q_res.json()[0]
                    existing_matches[db_row["match_id"]] = db_row
                    break

        actual_db_match_id = db_row["match_id"] if db_row else (
            clean_req_id if clean_req_id.startswith("espn_") else f"espn_{raw_target_id}"
        )

        if actual_db_match_id not in existing_snaps:
            snap_res = await client.get(
                f"{SUPABASE_URL}/rest/v1/prediction_snapshots?match_id=eq.{actual_db_match_id}&order=created_at.desc&limit=500",
                headers=supa_headers(),
            )
            if snap_res.status_code == 200:
                # Restore chronological order to match fetch_existing_data().
                existing_snaps[actual_db_match_id] = list(reversed(snap_res.json()))

        ordered_leagues: List[Tuple[str, str]] = []
        if db_row and db_row.get("league"):
            pref_cn = str(db_row["league"]).strip()
            pref_slug = LEAGUE_CN_TO_SLUG.get(pref_cn)
            if pref_slug:
                ordered_leagues.append((pref_slug, pref_cn))
        for item in ALL_SEARCH_LEAGUES:
            if item not in ordered_leagues:
                ordered_leagues.append(item)

        if raw_target_id.isdigit():
            sem = asyncio.Semaphore(5)

            async def probe_summary(l_slug: str, l_cn: str):
                async with sem:
                    try:
                        sum_url = f"{ESPN_BASE}/{l_slug}/summary?event={raw_target_id}"
                        s_resp = await client.get(sum_url, timeout=6.0, headers=ESPN_HEADERS)
                        if s_resp.status_code == 200:
                            s_json = s_resp.json()
                            h_comps = ((s_json.get("header") or {}).get("competitions")) or []
                            if h_comps:
                                return l_slug, l_cn, s_json, h_comps
                    except Exception:
                        pass
                    return None

            # Return as soon as any league resolves this ESPN event. The previous
            # gather() waited for every league probe (up to ~30 requests x 6s),
            # even when the first, database-matched league had already succeeded.
            probe_tasks = [
                asyncio.create_task(probe_summary(slug, cn))
                for slug, cn in ordered_leagues
            ]
            hit = None
            try:
                for completed_probe in asyncio.as_completed(probe_tasks):
                    candidate = await completed_probe
                    if candidate is not None:
                        hit = candidate
                        break
            finally:
                for task in probe_tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*probe_tasks, return_exceptions=True)
            if hit:
                league_slug, league_cn, sum_json, header_comps = hit
                synthetic_ev = {
                    "id": raw_target_id,
                    "date": header_comps[0].get("date") or (db_row.get("match_date") if db_row else now_utc.isoformat()),
                    "competitions": header_comps,
                }
                result = await execute_single_match_update(
                    client=client,
                    now_utc=now_utc,
                    league_slug=league_slug,
                    league_cn=(db_row.get("league") if db_row and db_row.get("league") else league_cn),
                    ev=synthetic_ev,
                    existing_matches=existing_matches,
                    existing_snaps=existing_snaps,
                    is_manual_force=True,
                    override_mode=mode,
                    prefetched_summary=sum_json,
                    target_db_match_id=actual_db_match_id,
                    ratings_map=ratings_map,
                )
                return {"status": "ok", "source": "espn_summary", "cooldown_untouched": True, "event": result}

        if db_row and db_row.get("match_date"):
            try:
                m_dt = _parse_iso_utc(str(db_row["match_date"]))
                single_days = [(m_dt + timedelta(days=d)).strftime("%Y%m%d") for d in (0, -1, 1)]
                for league_slug, league_cn in ordered_leagues:
                    for d_str in single_days:
                        try:
                            sb_url = f"{ESPN_BASE}/{league_slug}/scoreboard?dates={d_str}"
                            resp = await client.get(sb_url, timeout=6.0, headers=ESPN_HEADERS)
                            if resp.status_code != 200:
                                continue
                            for ev in (resp.json().get("events") or []):
                                if str(ev.get("id") or "") == raw_target_id or _team_names_match(
                                    db_row.get("home_team", ""), db_row.get("away_team", ""), ev
                                ):
                                    result = await execute_single_match_update(
                                        client=client,
                                        now_utc=now_utc,
                                        league_slug=league_slug,
                                        league_cn=db_row.get("league") or league_cn,
                                        ev=ev,
                                        existing_matches=existing_matches,
                                        existing_snaps=existing_snaps,
                                        is_manual_force=True,
                                        override_mode=mode,
                                        target_db_match_id=actual_db_match_id,
                                        ratings_map=ratings_map,
                                    )
                                    return {"status": "ok", "source": "espn_scoreboard_match", "cooldown_untouched": True, "event": result}
                        except Exception:
                            continue
            except Exception:
                pass

        if db_row:
            fallback_ev = _build_synthetic_event_from_db(db_row, now_utc)
            resolved_fallback_slug = LEAGUE_CN_TO_SLUG.get(str(db_row.get("league") or "").strip(), "db_fallback")
            result = await execute_single_match_update(
                client=client,
                now_utc=now_utc,
                league_slug=resolved_fallback_slug,
                league_cn=db_row.get("league") or "焦点赛事",
                ev=fallback_ev,
                existing_matches=existing_matches,
                existing_snaps=existing_snaps,
                is_manual_force=True,
                override_mode=mode,
                prefetched_summary={},
                target_db_match_id=actual_db_match_id,
                ratings_map=ratings_map,
            )
            return {"status": "ok", "source": "db_record_fallback", "cooldown_untouched": True, "event": result}

    return {
        "status": "not_found",
        "error": f"数据库中不存在比赛记录 {actual_db_match_id}",
    }


@app.get("/force-match/{match_id}")
@app.post("/force-match/{match_id}")
async def force_match_update(
    match_id: str,
    mode: Optional[str] = Query(
        default="AUTO",
        description="AUTO / PREMATCH_INITIAL / PREMATCH_6H / PREMATCH_INTEL / LINEUP / HALFTIME / FULLTIME / LIVE_TICK",
    ),
):
    return await _match_update_gate.run_manual(
        lambda: _force_match_update_impl(match_id, mode)
    )


async def _force_player_backfill_impl(match_id: str):
    """Refresh player match statistics for one existing match only.

    Reuses the existing final snapshot and upserts the existing feature archive;
    it never inserts a match row or runs team post-match learning.
    """
    now_utc = datetime.now(timezone.utc)
    if not SUPABASE_URL or not SUPABASE_KEY:
        return {"status": "error", "error": "Missing Supabase configuration"}
    clean_id = match_id.strip()
    raw_id = clean_id.replace("espn_", "").strip()
    target_id = clean_id if clean_id.startswith("espn_") else f"espn_{raw_id}"
    async with httpx.AsyncClient(timeout=90.0) as client:
        existing_matches, existing_snaps, ratings_map = await fetch_existing_data(client, use_cache=True)
        match_row = existing_matches.get(target_id)
        if not match_row:
            return {"status": "not_found", "match_id": target_id}
        if str(match_row.get("status") or "").upper() != "FINISHED":
            return {"status": "skipped", "reason": "match_not_finished", "match_id": target_id}
        if not existing_snaps.get(target_id):
            return {"status": "skipped", "reason": "no_existing_snapshots", "match_id": target_id}
        result = await backfill_recent_player_performances(
            client=client,
            now_utc=now_utc,
            existing_matches={target_id: match_row},
            existing_snaps={target_id: existing_snaps[target_id]},
            ratings_map=ratings_map,
            force_match_ids={target_id},
        )
        return {"status": "ok", "duplicate_match_created": False, "team_learning_rerun": False, **result}



@app.get("/force-player-backfill/{match_id}")
@app.post("/force-player-backfill/{match_id}")
async def force_player_backfill(match_id: str):
    return await _match_update_gate.run_manual(
        lambda: _force_player_backfill_impl(match_id)
    )


def _minimal_scoreboard_state(ev: Dict[str, Any], league_cn: str, now_utc: datetime) -> Optional[Dict[str, Any]]:
    """Extract only schedule/score/clock fields; never fetch match detail here."""
    comps = ev.get("competitions") or []
    if not comps:
        return None
    comp = comps[0]
    competitors = comp.get("competitors") or []
    if len(competitors) < 2:
        return None

    home_comp = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
    away_comp = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])
    raw_id = str(ev.get("id") or "").strip()
    if not raw_id:
        return None

    home_team = str((home_comp.get("team") or {}).get("displayName") or "主队")
    away_team = str((away_comp.get("team") or {}).get("displayName") or "客队")
    try:
        home_score = int(home_comp.get("score") or 0)
        away_score = int(away_comp.get("score") or 0)
    except (TypeError, ValueError):
        home_score, away_score = 0, 0
    score_breakdown = extract_match_score_breakdown(
        home_comp, away_comp, ev.get("status") or comp.get("status") or {}
    )
    if score_breakdown.get("regulation_score_known"):
        home_score = int(score_breakdown["regulation_home_score"] or 0) + int(score_breakdown["extra_time_home_score"] or 0)
        away_score = int(score_breakdown["regulation_away_score"] or 0) + int(score_breakdown["extra_time_away_score"] or 0)

    candidates = []
    for candidate in (ev.get("status") or {}, comp.get("status") or {}):
        if candidate:
            status_type = candidate.get("type") or {}
            state = str(status_type.get("state") or candidate.get("state") or "").strip().lower()
            name = str(status_type.get("name") or "").strip().upper()
            detail = " ".join(str(status_type.get(k) or candidate.get(k) or "") for k in (
                "description", "detail", "shortDetail", "displayName"
            )).strip().upper()
            # ESPN normally exposes type.state='in', but soccer feeds can expose
            # the explicit phase in type.name/detail while the coarse state lags.
            # Recognize only unambiguous active-play phases; do not infer LIVE
            # merely from kickoff time or a non-zero score.
            active_markers = (
                "IN_PROGRESS", "FIRST_HALF", "SECOND_HALF", "HALFTIME",
                "HALF_TIME", "EXTRA_TIME", "OVERTIME", "PENALTIES",
                "PENALTY_SHOOTOUT", "SHOOTOUT",
            )
            active_detail_markers = (
                "IN PROGRESS", "FIRST HALF", "1ST HALF", "SECOND HALF",
                "2ND HALF", "HALF TIME", "HALFTIME", "EXTRA TIME",
                "PENALT", "SHOOTOUT",
            )
            is_active = (
                state == "in"
                or any(marker in name for marker in active_markers)
                or any(marker in detail for marker in active_detail_markers)
            )
            is_finished = (
                state == "post"
                or bool(status_type.get("completed"))
                or "FINAL" in name
                or name in {"STATUS_FULL_TIME", "STATUS_FULLTIME"}
            )
            candidates.append((state, name, candidate, is_active, is_finished))
    finished = next((x for x in candidates if x[4]), None)
    live = [x for x in candidates if x[3]]
    live_state = max(
        live,
        key=lambda x: (
            int(x[2].get("period") or 1),
            int(is_halftime_status(x[2])),
            parse_clock_info(x[2], "IN_PLAY")[0],
        ),
        default=None,
    )
    # ESPN's event-level and competition-level status can briefly disagree.
    # A stale POST/FINAL at 90' must not suppress a still-live second-half
    # status carrying stoppage-time progress (90+). Keep polling until the
    # provider's live clock has actually passed 90 or the final state catches up.
    if finished and live_state:
        finished_obj = finished[2]
        live_obj = live_state[2]
        finished_phase = espn_match_phase(finished_obj)
        live_phase = espn_match_phase(live_obj)
        finished_minute = parse_clock_info(finished_obj, "IN_PLAY")[0]
        live_minute = parse_clock_info(live_obj, "IN_PLAY")[0]
        try:
            finished_period = int(finished_obj.get("period") or 1)
        except (TypeError, ValueError):
            finished_period = 1
        try:
            live_period = int(live_obj.get("period") or 1)
        except (TypeError, ValueError):
            live_period = 1
        # Prefer the demonstrably later live phase from either ESPN layer.
        # This covers stale FINAL entries in regular time and either ET period.
        live_phase_is_later = (
            (live_phase in ("EXTRA_TIME_1", "EXTRA_TIME_2") and finished_phase == "REGULAR")
            or (live_phase == "PENALTIES" and finished_phase != "PENALTIES")
            or live_period > finished_period
            or live_minute > finished_minute
        )
        if live_phase_is_later:
            finished = None
    if finished:
        status_obj = finished[2]
        norm_status = "FINISHED"
    elif live_state:
        status_obj = live_state[2]
        phase = espn_match_phase(status_obj)
        if phase == "PENALTIES":
            norm_status = "PENALTIES"
        elif phase in ("EXTRA_TIME_1", "EXTRA_TIME_2"):
            norm_status = "EXTRA_TIME"
        else:
            norm_status = "PAUSED" if is_halftime_status(status_obj) else "IN_PLAY"
    else:
        status_obj = candidates[0][2] if candidates else {}
        norm_status = "SCHEDULED"

    match_date = str(ev.get("date") or comp.get("date") or now_utc.isoformat())
    minute_val, clock_label = parse_clock_info(status_obj, norm_status)
    display_clock = str(status_obj.get("displayClock") or "").strip()
    clock_seconds = max(0, minute_val * 60)
    mmss = re.match(r"^(\d{1,3}):(\d{2})$", display_clock)
    if mmss:
        clock_seconds = int(mmss.group(1)) * 60 + int(mmss.group(2))
        period = int(status_obj.get("period") or 1)
        if period == 2 and clock_seconds <= 45 * 60:
            clock_seconds += 45 * 60
        elif period == 3 and clock_seconds <= 15 * 60:
            clock_seconds += 90 * 60
        elif period == 4 and clock_seconds <= 15 * 60:
            clock_seconds += 105 * 60
    elif norm_status in ("IN_PLAY", "EXTRA_TIME"):
        clock_seconds = minute_val * 60
    elif norm_status == "PENALTIES":
        clock_seconds = 120 * 60
    elif norm_status == "PAUSED":
        clock_seconds = minute_val * 60

    round_label = extract_cup_round_label(ev, LEAGUE_CN_TO_SLUG.get(league_cn))
    return {
        "match_id": f"espn_{raw_id}",
        **score_breakdown,
        "round_label": round_label,
        "league": league_cn,
        "match_date": match_date,
        "home_team": home_team,
        "away_team": away_team,
        "home_logo_url": "",
        "away_logo_url": "",
        "league_logo_url": "",
        "league_logo_source": _extract_espn_logo_url(
            ev.get("league") or comp.get("league") or {}
        ),
        "status": norm_status,
        "home_score": home_score,
        "away_score": away_score,
        "clock_minute": minute_val,
        "clock_label": clock_label,
        "clock_seconds": clock_seconds,
    }


_HISTORICAL_COMPETITION_ALIASES = {
    "英超": "eng.1", "premier league": "eng.1", "english premier league": "eng.1",
    "西甲": "esp.1", "la liga": "esp.1", "laliga": "esp.1", "spanish laliga": "esp.1",
    "意甲": "ita.1", "serie a": "ita.1", "italian serie a": "ita.1",
    "德甲": "ger.1", "bundesliga": "ger.1", "german bundesliga": "ger.1",
    "法甲": "fra.1", "ligue 1": "fra.1", "french ligue 1": "fra.1",
    "欧冠": "uefa.champions", "champions league": "uefa.champions",
    "uefa champions league": "uefa.champions",
    "欧联": "uefa.europa", "europa league": "uefa.europa",
    "uefa europa league": "uefa.europa",
    "欧协联": "uefa.europa.conf", "conference league": "uefa.europa.conf",
    "uefa conference league": "uefa.europa.conf",
    "足总杯": "eng.fa", "fa cup": "eng.fa", "english fa cup": "eng.fa",
    "英联杯": "eng.league_cup", "efl cup": "eng.league_cup",
    "carabao cup": "eng.league_cup", "league cup": "eng.league_cup",
    "国王杯": "esp.copa_del_rey", "copa del rey": "esp.copa_del_rey",
    "意大利杯": "ita.coppa_italia", "coppa italia": "ita.coppa_italia",
    "德国杯": "ger.dfb_pokal", "dfb pokal": "ger.dfb_pokal",
    "法国杯": "fra.coupe_de_france", "coupe de france": "fra.coupe_de_france",
}


def _historical_competition_slug(label: Any) -> str:
    raw = str(label or "").strip().casefold()
    return _HISTORICAL_COMPETITION_ALIASES.get(raw, LEAGUE_CN_TO_SLUG.get(str(label or "").strip(), ""))


async def _backfill_recent_historical_match_logos(
    client: httpx.AsyncClient,
    identity_context: Dict[str, Any],
    now_utc: datetime,
) -> Dict[str, Any]:
    """Repair missing crests on already-finished ESPN fixtures.

    This only reads ESPN scoreboard metadata and writes logo URL columns.
    It does not touch predictions, snapshots, Elo, ratings, or learning.
    """
    global _DFIS_LOGO_BACKFILL_LAST_AT
    if (
        _DFIS_LOGO_BACKFILL_LAST_AT is not None
        and now_utc - _DFIS_LOGO_BACKFILL_LAST_AT < _DFIS_LOGO_BACKFILL_TTL
    ):
        return {"status": "cached", "rows_checked": 0, "rows_updated": 0}
    _DFIS_LOGO_BACKFILL_LAST_AT = now_utc

    since = (now_utc - timedelta(days=30)).isoformat()
    try:
        response = await client.get(
            f"{SUPABASE_URL}/rest/v1/matches_history",
            params={
                "select": (
                    "match_id,league,match_date,home_team,away_team,"
                    "home_logo_url,away_logo_url,league_logo_url"
                ),
                "status": "eq.FINISHED",
                "match_date": f"gte.{since}",
                "or": "(home_logo_url.is.null,away_logo_url.is.null,league_logo_url.is.null)",
                "order": "match_date.desc",
                "limit": "180",
            },
            headers=supa_headers(),
        )
        response.raise_for_status()
        rows = response.json() if response.content else []
        if not isinstance(rows, list) or not rows:
            return {"status": "ok", "rows_checked": 0, "rows_updated": 0}

        grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for row in rows:
            match_id = str(row.get("match_id") or "")
            if not match_id.startswith("espn_"):
                continue
            slug = _historical_competition_slug(row.get("league"))
            if not slug:
                continue
            kickoff = _parse_iso_utc(str(row.get("match_date") or ""), now_utc)
            day_token = kickoff.strftime("%Y%m%d")
            grouped.setdefault((slug, day_token), []).append(row)

        if not grouped:
            return {"status": "ok", "rows_checked": len(rows), "rows_updated": 0}

        updated = 0
        matched = 0
        errors = 0
        sem = asyncio.Semaphore(4)

        async def repair_group(slug: str, day_token: str, targets: List[Dict[str, Any]]) -> Dict[str, int]:
            nonlocal updated, matched, errors
            async with sem:
                try:
                    scoreboard = await client.get(
                        f"{ESPN_BASE}/{slug}/scoreboard?dates={day_token}",
                        timeout=10.0,
                        headers=ESPN_HEADERS,
                    )
                    scoreboard.raise_for_status()
                    payload = scoreboard.json()
                    events = {
                        str(event.get("id") or ""): event
                        for event in (payload.get("events") or [])
                        if isinstance(event, dict) and event.get("id")
                    }
                    league_rows = payload.get("leagues") or []
                    league_payload = (
                        league_rows[0] if league_rows and isinstance(league_rows[0], dict) else {}
                    )
                    competition_url = await _persist_football_logo_asset(
                        client, f"competition:{slug}", league_payload
                    )
                    local_updated = 0
                    local_matched = 0
                    for row in targets:
                        raw_id = str(row.get("match_id") or "")[5:]
                        event = events.get(raw_id)
                        if not event:
                            continue
                        comps = event.get("competitions") or []
                        if not comps:
                            continue
                        competitors = comps[0].get("competitors") or []
                        if len(competitors) < 2:
                            continue
                        home = next(
                            (item for item in competitors if item.get("homeAway") == "home"),
                            competitors[0],
                        )
                        away = next(
                            (item for item in competitors if item.get("homeAway") == "away"),
                            competitors[1],
                        )
                        home_team = home.get("team") or {}
                        away_team = away.get("team") or {}
                        if not isinstance(home_team, dict) or not isinstance(away_team, dict):
                            continue
                        local_matched += 1
                        identities = await _ensure_espn_team_lifecycle(
                            client,
                            slug,
                            home_team,
                            away_team,
                            row.get("match_date"),
                            ratings_map=identity_context,
                        )
                        patch: Dict[str, str] = {}
                        for side, identity in (
                            ("home", (identities or {}).get("home")),
                            ("away", (identities or {}).get("away")),
                        ):
                            if row.get(f"{side}_logo_url") or not identity:
                                continue
                            logo_url = str(identity.get("logo_url") or "").strip()
                            if logo_url:
                                patch[f"{side}_logo_url"] = logo_url
                        if not row.get("league_logo_url") and competition_url:
                            patch["league_logo_url"] = competition_url
                        if patch:
                            patched = await client.patch(
                                f"{SUPABASE_URL}/rest/v1/matches_history",
                                params={"match_id": f"eq.{row['match_id']}"},
                                headers=supa_headers(),
                                json=patch,
                            )
                            patched.raise_for_status()
                            local_updated += 1
                    return {
                        "matched": local_matched,
                        "updated": local_updated,
                        "errors": 0,
                    }
                except Exception as exc:
                    print("DFIS_HISTORICAL_LOGO_BACKFILL_GROUP_ERROR", {
                        "league": slug,
                        "date": day_token,
                        "error": f"{type(exc).__name__}: {str(exc)[:160]}",
                    }, flush=True)
                    return {"matched": 0, "updated": 0, "errors": 1}

        # Bound each pass to at most eight scoreboard requests. The six-hour
        # cooldown lets the next pass continue with still-missing rows, without
        # adding a large burst of work to the regular prediction scheduler.
        selected_groups = list(grouped.items())[:8]
        results = await asyncio.gather(*[
            repair_group(slug, day, targets)
            for (slug, day), targets in selected_groups
        ])
        for result in results:
            matched += result["matched"]
            updated += result["updated"]
            errors += result["errors"]

        summary = {
            "status": "completed_with_errors" if errors else "ok",
            "rows_checked": len(rows),
            "groups_total": len(grouped),
            "groups_processed": len(selected_groups),
            "fixtures_matched": matched,
            "rows_updated": updated,
            "errors": errors,
        }
        print("DFIS_HISTORICAL_LOGO_BACKFILL", summary, flush=True)
        return summary
    except Exception as exc:
        print("DFIS_HISTORICAL_LOGO_BACKFILL_ERROR", {
            "error": f"{type(exc).__name__}: {str(exc)[:180]}",
        }, flush=True)
        return {"status": "failed", "rows_checked": 0, "rows_updated": 0, "errors": 1}


async def _sync_active_match_facts() -> Dict[str, Any]:
    """Refresh active-match score/status/clock independently of the long AI tick.

    The regular /tick pipeline can spend minutes on team identity, historical
    context and prediction work. Cron calls must still update live score facts
    while that pipeline is in flight.
    """
    now_utc = datetime.now(timezone.utc)
    if not SUPABASE_URL or not SUPABASE_KEY:
        return {"status": "disabled", "updated": 0}
    if _DFIS_FAST_LIVE_FACT_LOCK.locked():
        return {"status": "already_running", "updated": 0}

    async with _DFIS_FAST_LIVE_FACT_LOCK:
        since = (now_utc - timedelta(hours=3)).isoformat()
        until = (now_utc + timedelta(minutes=30)).isoformat()
        updated_rows: List[Dict[str, Any]] = []
        errors: List[str] = []
        checked = 0

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                rows_resp = await client.get(
                    f"{SUPABASE_URL}/rest/v1/matches_history",
                    params={
                        "select": (
                            "match_id,league,match_date,home_team,away_team,status,"
                            "home_score,away_score,clock_minute,clock_label,clock_seconds"
                        ),
                        "and": f"(match_date.gte.{since},match_date.lte.{until})",
                        "status": "in.(SCHEDULED,IN_PLAY,PAUSED,EXTRA_TIME,PENALTIES)",
                        "order": "match_date.asc",
                        "limit": "300",
                    },
                    headers=supa_headers(),
                )
                rows_resp.raise_for_status()
                rows = rows_resp.json() if rows_resp.content else []
                if not isinstance(rows, list) or not rows:
                    return {"status": "ok", "checked": 0, "updated": 0}

                candidates = []
                for row in rows:
                    match_id = str(row.get("match_id") or "")
                    if not match_id.startswith("espn_"):
                        continue
                    raw_id = match_id[5:]
                    if not raw_id.isdigit():
                        continue
                    status = str(row.get("status") or "").upper()
                    kickoff = _parse_iso_utc(str(row.get("match_date") or ""), now_utc)
                    mins_to_ko = (kickoff - now_utc).total_seconds() / 60.0
                    is_active = status in ("IN_PLAY", "PAUSED", "EXTRA_TIME", "PENALTIES")
                    is_near_kickoff = status == "SCHEDULED" and -90.0 <= mins_to_ko <= 30.0
                    if not (is_active or is_near_kickoff):
                        continue
                    last_at = _DFIS_FAST_LIVE_FACT_LAST_AT.get(match_id)
                    if last_at and now_utc - last_at < _DFIS_FAST_LIVE_FACT_INTERVAL:
                        continue
                    slug = _historical_competition_slug(row.get("league"))
                    if not slug:
                        continue
                    candidates.append((last_at or datetime.min.replace(tzinfo=timezone.utc), match_id, raw_id, slug, row))

                if not candidates:
                    return {"status": "ok", "checked": 0, "updated": 0}

                # Round-robin across busy match slates. Keep the request cap,
                # but give extra time / shootouts priority when multiple fixtures
                # have never been polled in this worker (e.g. after a deploy restart).
                # Otherwise lower-ID regular-time fixtures can occupy the first batch
                # and leave decisive cup extra time waiting behind them.
                def _fast_live_priority(item):
                    row_status = str((item[4] or {}).get("status") or "").upper()
                    return 0 if row_status in ("EXTRA_TIME", "PENALTIES") else 1

                candidates.sort(key=lambda item: (
                    item[0], _fast_live_priority(item), item[1]
                ))
                selected = candidates[:8]
                for _, match_id, _, _, _ in selected:
                    _DFIS_FAST_LIVE_FACT_LAST_AT[match_id] = now_utc

                sem = asyncio.Semaphore(2)

                async def refresh_one(candidate):
                    _last_at, match_id, raw_id, slug, row = candidate
                    nonlocal checked
                    async with sem:
                        try:
                            response = await client.get(
                                f"{ESPN_BASE}/{slug}/summary?event={raw_id}",
                                timeout=8.0,
                                headers=ESPN_HEADERS,
                            )
                            response.raise_for_status()
                            payload = response.json()
                            header = payload.get("header") or {}
                            competitions = header.get("competitions") or payload.get("competitions") or []
                            if not competitions or not isinstance(competitions[0], dict):
                                return None
                            comp = competitions[0]
                            synthetic_event = {
                                "id": raw_id,
                                "date": header.get("date") or comp.get("date") or row.get("match_date"),
                                "status": header.get("status") or {},
                                "competitions": [comp],
                            }
                            if not synthetic_event["status"]:
                                synthetic_event["status"] = comp.get("status") or {}
                            state = _minimal_scoreboard_state(
                                synthetic_event, str(row.get("league") or ""), now_utc
                            )
                            if not state:
                                return None

                            competitors = comp.get("competitors") or []
                            home_comp = next(
                                (c for c in competitors if c.get("homeAway") == "home"),
                                competitors[0] if competitors else {},
                            )
                            away_comp = next(
                                (c for c in competitors if c.get("homeAway") == "away"),
                                competitors[1] if len(competitors) > 1 else {},
                            )
                            home_team_payload = home_comp.get("team") or {}
                            home_team_id = str(home_team_payload.get("id") or "")
                            home_team = str(home_team_payload.get("displayName") or row.get("home_team") or "")
                            away_team_payload = away_comp.get("team") or {}
                            away_team = str(away_team_payload.get("displayName") or row.get("away_team") or "")

                            # The event ledger can reveal a credited goal before the
                            # compact scoreboard/header score catches up.
                            live_events = extract_concrete_events(
                                payload, home_team_id, home_team, away_team
                            )
                            event_home, event_away = reconcile_score_from_events(
                                int(state.get("home_score") or 0),
                                int(state.get("away_score") or 0),
                                live_events,
                            )
                            provider_pair = (
                                int(state.get("home_score") or 0),
                                int(state.get("away_score") or 0),
                            )
                            state["home_score"] = max(
                                int(row.get("home_score") or 0), int(event_home or 0)
                            )
                            state["away_score"] = max(
                                int(row.get("away_score") or 0), int(event_away or 0)
                            )

                            old_status = str(row.get("status") or "SCHEDULED").upper()
                            new_status = str(state.get("status") or "SCHEDULED").upper()
                            if (
                                old_status in ("IN_PLAY", "PAUSED", "EXTRA_TIME", "PENALTIES")
                                and new_status == "SCHEDULED"
                            ):
                                new_status = old_status

                            old_minute = int(row.get("clock_minute") or 0)
                            new_minute = max(old_minute, int(state.get("clock_minute") or 0))
                            old_seconds = int(row.get("clock_seconds") or 0)
                            new_seconds = max(old_seconds, int(state.get("clock_seconds") or 0))
                            patch = {
                                "status": new_status,
                                "home_score": int(state["home_score"]),
                                "away_score": int(state["away_score"]),
                                "clock_minute": new_minute,
                                "clock_seconds": new_seconds,
                            }
                            if new_minute > old_minute or not row.get("clock_label"):
                                patch["clock_label"] = state.get("clock_label") or row.get("clock_label") or ""
                            changed = any(
                                str(row.get(key) if row.get(key) is not None else "") != str(value)
                                for key, value in patch.items()
                            )
                            if not changed:
                                checked += 1
                                return None
                            patch["clock_observed_at"] = now_utc.isoformat()
                            write = await client.patch(
                                f"{SUPABASE_URL}/rest/v1/matches_history",
                                params={"match_id": f"eq.{match_id}"},
                                headers=supa_headers(),
                                json=patch,
                            )
                            write.raise_for_status()
                            result = {"match_id": match_id, **patch}
                            checked += 1
                            print("[DFIS_FAST_LIVE_FACTS]", {
                                "match_id": match_id,
                                "status": new_status,
                                "score": f"{patch['home_score']}-{patch['away_score']}",
                                "minute": new_minute,
                                "provider_score": f"{provider_pair[0]}-{provider_pair[1]}",
                                "events_seen": len(live_events),
                            }, flush=True)
                            return result
                        except Exception as exc:
                            errors.append(
                                f"{match_id}: {type(exc).__name__}: {str(exc)[:160]}"
                            )
                            print("[DFIS_FAST_LIVE_FACT_ERROR]", {
                                "match_id": match_id,
                                "error": f"{type(exc).__name__}: {str(exc)[:160]}",
                            }, flush=True)
                            checked += 1
                            return None

                results = await asyncio.gather(*(refresh_one(item) for item in selected))
                updated_rows = [item for item in results if item]
                update_cached_match_rows(updated_rows)
                # Keep the throttle bounded if many one-off fixtures accumulate.
                if len(_DFIS_FAST_LIVE_FACT_LAST_AT) > 500:
                    cutoff = now_utc - timedelta(hours=6)
                    for stale_id, stamped_at in list(_DFIS_FAST_LIVE_FACT_LAST_AT.items()):
                        if stamped_at < cutoff:
                            _DFIS_FAST_LIVE_FACT_LAST_AT.pop(stale_id, None)

        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {str(exc)[:180]}")
            print("[DFIS_FAST_LIVE_FACT_SYNC_ERROR]", {
                "error": f"{type(exc).__name__}: {str(exc)[:180]}",
            }, flush=True)

        return {
            "status": "ok" if not errors else "partial",
            "checked": checked,
            "updated": len(updated_rows),
            "errors": errors[:3],
        }


async def _run_tick_impl():
    global _DFIS_NIGHTLY_ATTEMPT_DATE
    global _DFIS_MODEL_REFRESH_TARGET_VERSION
    global _DFIS_MODEL_REFRESH_PENDING_IDS, _DFIS_MODEL_REFRESH_ATTEMPT_AT
    global _DFIS_MODEL_REFRESH_LAST_STARTED_AT
    now_utc = datetime.now(timezone.utc)
    if not SUPABASE_URL or not SUPABASE_KEY:
        return {
            "status": "error", "time": now_utc.isoformat(),
            "matches_scanned": 0, "triggered_count": 0,
            "errors": ["Missing SUPABASE_URL or SUPABASE_SERVICE_KEY"],
        }

    day_tokens = [
        (now_utc + timedelta(days=offset)).strftime("%Y%m%d")
        for offset in (0, 1, 2)
    ]
    errors: List[str] = []
    triggered_events: List[Dict[str, Any]] = []
    postmatch_learning_results: List[Dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=90.0) as client:
        # Phase 1: every minute, read fixture/scoreboard data only.
        # Keep the same 3-day coverage and per-request timeout, but fetch each
        # competition's independent date windows concurrently. The old nested
        # loop serialized 3 requests per league and added an artificial sleep
        # after every request, unnecessarily extending every scheduler tick.
        scoreboard_sem = asyncio.Semaphore(4)

        async def fetch_league_events(league_slug: str, league_cn: str):
            async def fetch_day(day_str: str):
                async with scoreboard_sem:
                    try:
                        url = f"{ESPN_BASE}/{league_slug}/scoreboard?dates={day_str}"
                        resp = await client.get(url, timeout=8.0, headers=ESPN_HEADERS)
                        if resp.status_code != 200:
                            return day_str, False, {}, {}, (
                                f"{league_slug} scoreboard({day_str}) HTTP {resp.status_code}"
                            )
                        payload = resp.json()
                        league_rows = payload.get("leagues") or []
                        logo_payload = (
                            league_rows[0]
                            if league_rows and isinstance(league_rows[0], dict) else {}
                        )
                        events = {
                            str(ev.get("id")): ev
                            for ev in (payload.get("events") or [])
                            if isinstance(ev, dict) and ev.get("id")
                        }
                        return day_str, True, events, logo_payload, ""
                    except Exception as exc:
                        return day_str, False, {}, {}, (
                            f"{league_slug} scoreboard({day_str}) err: "
                            f"{type(exc).__name__}: {exc}"
                        )

            day_results = await asyncio.gather(
                *(fetch_day(day_str) for day_str in day_tokens)
            )
            events_by_id: Dict[str, Dict[str, Any]] = {}
            league_logo_payload: Dict[str, Any] = {}
            league_ok = False
            all_day_queries_ok = True
            last_err = ""
            for _day, day_ok, day_events, day_logo, day_error in day_results:
                if day_ok:
                    league_ok = True
                    events_by_id.update(day_events)
                    if not league_logo_payload and day_logo:
                        league_logo_payload = day_logo
                else:
                    all_day_queries_ok = False
                    last_err = day_error or last_err

            # Preserve the existing fallback behavior when all dated requests fail.
            if not league_ok:
                async with scoreboard_sem:
                    try:
                        resp = await client.get(
                            f"{ESPN_BASE}/{league_slug}/scoreboard",
                            timeout=8.0, headers=ESPN_HEADERS,
                        )
                        if resp.status_code == 200:
                            league_ok = True
                            payload = resp.json()
                            league_rows = payload.get("leagues") or []
                            if league_rows and isinstance(league_rows[0], dict):
                                league_logo_payload = league_rows[0]
                            for ev in (payload.get("events") or []):
                                event_id = str(ev.get("id") or "")
                                if event_id:
                                    events_by_id[event_id] = ev
                        else:
                            last_err = f"{league_slug} scoreboard HTTP {resp.status_code}"
                    except Exception as exc:
                        last_err = (
                            f"{league_slug} scoreboard err: {type(exc).__name__}: {exc}"
                        )
            return (
                league_slug, league_cn, league_ok, events_by_id, last_err,
                all_day_queries_ok, league_logo_payload,
            )

        scoreboard_started_at = datetime.now(timezone.utc)
        league_results = await asyncio.gather(
            *[fetch_league_events(slug, cn) for slug, cn in SCHEDULED_LEAGUES]
        )
        scoreboard_elapsed_ms = int(
            (datetime.now(timezone.utc) - scoreboard_started_at).total_seconds() * 1000
        )
        print("DFIS_TICK_PHASE", {
            "phase": "scoreboard_fetch",
            "elapsed_ms": scoreboard_elapsed_ms,
            "competitions": len(SCHEDULED_LEAGUES),
            "date_windows_per_competition": len(day_tokens),
            "request_concurrency_limit": 8,
        }, flush=True)

        event_records: Dict[str, Dict[str, Any]] = {}
        for league_slug, league_cn, league_ok, events_by_id, last_err, _day_window_complete, league_logo_payload in league_results:
            if not league_ok:
                errors.append(last_err or f"{league_slug} scoreboard failed")
                continue
            for ev in events_by_id.values():
                state = _minimal_scoreboard_state(ev, league_cn, now_utc)
                if state:
                    event_records[state["match_id"]] = {
                        "league_slug": league_slug,
                        "league_cn": league_cn,
                        "event": ev,
                        "league_logo_payload": league_logo_payload,
                        "state": state,
                    }
                    state["league_logo_source"] = _extract_espn_logo_url(league_logo_payload)

        # ESPN's compact scoreboard often omits the tournament round. Fetch the
        # match summary only for cup fixtures whose round is still unknown, then
        # cache the result so routine schedule ticks do not repeatedly hit summary.
        cup_round_sem = asyncio.Semaphore(4)

        async def fetch_cup_round_metadata(match_id: str, item: Dict[str, Any]) -> None:
            slug = str(item.get("league_slug") or "")
            if slug not in CUP_COMPETITION_SLUGS:
                return
            state = item.get("state") or {}
            existing_round_label = str(state.get("round_label") or "").strip()
            # Revalidate legacy generic "资格赛" labels once: older broad
            # metadata scanning could persist this label on unrelated cup rounds.
            revalidate_legacy_qualification = existing_round_label == "资格赛"
            if existing_round_label and not revalidate_legacy_qualification:
                return
            cached = _CUP_ROUND_LABEL_CACHE.get(match_id)
            if cached and now_utc - cached[0] < _CUP_ROUND_LABEL_CACHE_TTL:
                if cached[1] and cached[1] != "资格赛":
                    state["round_label"] = cached[1]
                    return
                if not revalidate_legacy_qualification:
                    return
            raw_id = str((item.get("event") or {}).get("id") or "").strip()
            if not raw_id.isdigit():
                return
            async with cup_round_sem:
                try:
                    summary_url = f"{ESPN_BASE}/{slug}/summary?event={raw_id}"
                    summary_resp = await client.get(
                        summary_url, timeout=7.0, headers=ESPN_HEADERS
                    )
                    label = None
                    if summary_resp.status_code == 200:
                        summary = summary_resp.json()
                        header = summary.get("header") or {}
                        label = (
                            extract_cup_round_label(header, slug)
                            or extract_cup_round_label(summary, slug)
                        )
                    _CUP_ROUND_LABEL_CACHE[match_id] = (now_utc, label)
                    if summary_resp.status_code == 200:
                        # A successful authoritative summary lookup supersedes
                        # the legacy label, including clearing it when no round
                        # can be verified from the current provider payload.
                        state["round_label"] = label
                        state["_round_label_verified"] = True
                except Exception as exc:
                    print("DFIS_CUP_ROUND_LOOKUP_ERROR", {
                        "match_id": match_id,
                        "error": f"{type(exc).__name__}: {str(exc)[:140]}",
                    }, flush=True)

        await asyncio.gather(*[
            fetch_cup_round_metadata(match_id, item)
            for match_id, item in event_records.items()
        ])

        # Persist every configured competition crest independently of team identity
        # resolution. A league badge must not depend on either club being newly mapped.
        persisted_competition_logos: Dict[str, str] = {}
        for league_slug, _league_cn, league_ok, _events, _err, _complete, logo_payload in league_results:
            if not league_ok or not isinstance(logo_payload, dict):
                continue
            if not _extract_espn_logo_url(logo_payload):
                continue
            persisted_url = await _persist_football_logo_asset(
                client, f"competition:{league_slug}", logo_payload
            )
            if persisted_url:
                persisted_competition_logos[league_slug] = persisted_url

        for item in event_records.values():
            slug = str(item.get("league_slug") or "")
            logo_url = persisted_competition_logos.get(slug)
            if logo_url:
                state = item.get("state") or {}
                state["league_logo_url"] = logo_url

        scanned_count = len(event_records)

        # Register every team visible in the compact scoreboard scan, including
        # fixtures that are not due for a prediction refresh. This is metadata-only:
        # no snapshots, Elo replay, lambda calculation, or post-match learning.
        team_registry_summary: Dict[str, Any] = {
            "status": "ok",
            "fixtures_seen": 0,
            "teams_seen": 0,
            "identities_resolved": 0,
            "identity_conflicts": 0,
            "provisional_identities": 0,
            "domestic_memberships_seen": 0,
            "errors": 0,
        }
        try:
            identity_context = await _load_team_identity_context(client)
            registry_fixtures = scheduled_fixture_team_payloads(event_records.values())
            team_registry_summary["fixtures_seen"] = len(registry_fixtures)
            teams_seen = 0
            resolved = 0
            conflicts = 0
            provisional = 0
            memberships = 0
            for fixture in registry_fixtures:
                teams_seen += 2
                result = await _ensure_espn_team_lifecycle(
                    client,
                    fixture["namespace"],
                    fixture["home_team_payload"],
                    fixture["away_team_payload"],
                    fixture["kickoff_at"],
                    ratings_map=identity_context,
                )
                event_match_id = str(fixture.get("match_id") or "")
                event_item = event_records.get(event_match_id) if event_match_id else None
                event_state = (event_item or {}).get("state") or {}
                if event_item and event_state.get("league_logo_source"):
                    league_logo = await _persist_football_logo_asset(
                        client,
                        f"competition:{fixture.get('namespace') or ''}",
                        event_item.get("league_logo_payload") or {},
                    )
                    if league_logo:
                        event_state["league_logo_url"] = league_logo
                for side in ("home", "away"):
                    identity = (result or {}).get(side)
                    if identity and identity.get("logo_url"):
                        event_state[f"{side}_logo_url"] = identity["logo_url"]
                    if not identity:
                        continue
                    if identity.get("identity_conflict"):
                        conflicts += 1
                        continue
                    if identity.get("team_id"):
                        resolved += 1
                    if identity.get("identity_method") == "provisional_name":
                        provisional += 1
                    if identity.get("membership"):
                        memberships += 1
            team_registry_summary.update({
                "teams_seen": teams_seen,
                "identities_resolved": resolved,
                "identity_conflicts": conflicts,
                "provisional_identities": provisional,
                "domestic_memberships_seen": memberships,
            })
        except Exception as exc:
            # Registry failures are isolated from fixture synchronization and
            # never turn a valid prediction/learning tick into a failure.
            team_registry_summary["status"] = "degraded"
            team_registry_summary["errors"] = 1
            print("DFIS_TEAM_REGISTRY_TICK_ERROR", {
                "error": f"{type(exc).__name__}: {str(exc)[:180]}",
            }, flush=True)
        print("DFIS_TEAM_REGISTRY", team_registry_summary, flush=True)

        # Backfill crests on already-finished fixtures without re-running prediction
        # or learning. The 6-hour gate keeps this out of the hot path.
        historical_logo_backfill = await _backfill_recent_historical_match_logos(
            client, identity_context if "identity_context" in locals() else {}, now_utc
        )

        # The large historical refresh runs once in the Rome midnight window,
        # only after every scoreboard source succeeded and no live match is active.
        # Ordinary match updates reuse the same complete, write-through cache.
        nightly_maintenance_result: Optional[Dict[str, Any]] = None
        scoreboard_complete = (
            len(league_results) == len(SCHEDULED_LEAGUES)
            and all(bool(result[5]) for result in league_results)
        )
        has_live_matches = any(
            item["state"].get("status") in ("IN_PLAY", "PAUSED", "EXTRA_TIME", "PENALTIES")
            for item in event_records.values()
        )
        if _should_run_nightly_maintenance(
            now_utc,
            scoreboard_complete=scoreboard_complete,
            has_live_matches=has_live_matches,
            attempted_local_date=_DFIS_NIGHTLY_ATTEMPT_DATE,
        ):
            local_refresh_date = now_utc.astimezone(_GLOBAL_ELO_TIMEZONE).date().isoformat()
            # Record the attempt before starting the expensive read. A failed
            # refresh must not launch another archive/Elo replay on every tick.
            _DFIS_NIGHTLY_ATTEMPT_DATE = local_refresh_date
            try:
                _, _, refreshed_ratings = await fetch_existing_data(
                    client,
                    use_cache=True,
                    force_refresh=True,
                    refresh_elo=True,
                )
                elo_data = refreshed_ratings.get("_global_elo") or {}
                elo_cache_local_date = (
                    _GLOBAL_ELO_CACHE_AT.astimezone(_GLOBAL_ELO_TIMEZONE).date().isoformat()
                    if _GLOBAL_ELO_CACHE_AT else None
                )
                nightly_maintenance_result = {
                    "status": "completed",
                    "local_date": local_refresh_date,
                    "archive_rows_loaded": len(refreshed_ratings.get("_match_feature_archive") or []),
                    "global_elo_matches": int(elo_data.get("matches_used") or 0),
                    "elo_cache_local_date": elo_cache_local_date,
                    "ml_training_cache_hit": bool(refreshed_ratings.get("_ml_training_cache_hit")),
                }
                print("DFIS_NIGHTLY_MAINTENANCE", nightly_maintenance_result, flush=True)
            except Exception as exc:
                nightly_maintenance_result = {
                    "status": "failed",
                    "local_date": local_refresh_date,
                    "error": f"{type(exc).__name__}: {exc}"[:240],
                }
                errors.append(f"nightly maintenance failed: {type(exc).__name__}: {exc}")
                print("DFIS_NIGHTLY_MAINTENANCE", nightly_maintenance_result, flush=True)

        # Only compact match-control columns are fetched on ordinary scheduler ticks.
        state_resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/matches_history",
            params={
                "select": "match_id,match_date,status,home_score,away_score,last_pred_at,lineup_confirmed,is_learned,home_logo_url,away_logo_url,league_logo_url,round_label",
                "order": "match_date.desc",
                "limit": "500",
            },
            headers=supa_headers(),
        )
        state_resp.raise_for_status()
        state_rows = state_resp.json()
        state_map = {
            str(row.get("match_id") or ""): row
            for row in state_rows if row.get("match_id")
        }

        full_due_ids = set()
        lineup_poll_ids = set()
        lineup_summary_cache: Dict[str, Dict[str, Any]] = {}
        retry_pending_ids = set()

        # Never spend model-refresh capacity while any fixture is live. The
        # live schedule (including simultaneous goals and late-minute checkpoints)
        # always owns this tick; stale prematch refresh resumes after the slate ends.
        # A cold worker scans saved prematch diagnostics only in a quiet window.
        model_refresh_scan_due = (
            _DFIS_MODEL_REFRESH_TARGET_VERSION != ELO_VERSION
            and not has_live_matches
        )
        selected_model_refresh_ids = set()
        refresh_interval_open = (
            _DFIS_MODEL_REFRESH_LAST_STARTED_AT is None
            or now_utc - _DFIS_MODEL_REFRESH_LAST_STARTED_AT >= _DFIS_MODEL_REFRESH_MIN_INTERVAL
        )
        if (
            not has_live_matches
            and not model_refresh_scan_due
            and _DFIS_MODEL_REFRESH_PENDING_IDS
            and refresh_interval_open
        ):
            selected_batch, expired_ids = select_model_refresh_batch(
                pending_ids=_DFIS_MODEL_REFRESH_PENDING_IDS,
                event_records=event_records,
                state_map=state_map,
                attempted_at=_DFIS_MODEL_REFRESH_ATTEMPT_AT,
                now_utc=now_utc,
                batch_size=_DFIS_MODEL_REFRESH_BATCH_SIZE,
            )
            _DFIS_MODEL_REFRESH_PENDING_IDS.difference_update(expired_ids)
            selected_model_refresh_ids = set(selected_batch)
            full_due_ids.update(selected_model_refresh_ids)
            if selected_model_refresh_ids:
                print("DFIS_MODEL_VERSION_REFRESH_BATCH", {
                    "target_version": ELO_VERSION,
                    "pending": len(_DFIS_MODEL_REFRESH_PENDING_IDS),
                    "selected": sorted(selected_model_refresh_ids),
                    "batch_size": _DFIS_MODEL_REFRESH_BATCH_SIZE,
                    "minimum_interval_seconds": int(_DFIS_MODEL_REFRESH_MIN_INTERVAL.total_seconds()),
                }, flush=True)

        for match_id, item in event_records.items():
            state = item["state"]
            prev = state_map.get(match_id)
            if prev:
                previous_status = str(prev.get("status") or "").upper()
                incoming_status = str(state.get("status") or "").upper()
                if (
                    incoming_status == "SCHEDULED"
                    and previous_status in ("IN_PLAY", "PAUSED", "EXTRA_TIME", "PENALTIES", "FINISHED")
                ):
                    state["status"] = previous_status
                try:
                    state["home_score"] = max(
                        int(state.get("home_score") or 0),
                        int(prev.get("home_score") or 0),
                    )
                    state["away_score"] = max(
                        int(state.get("away_score") or 0),
                        int(prev.get("away_score") or 0),
                    )
                    state["clock_minute"] = max(
                        int(state.get("clock_minute") or 0),
                        int(prev.get("clock_minute") or 0),
                    )
                    state["clock_seconds"] = max(
                        int(state.get("clock_seconds") or 0),
                        int(prev.get("clock_seconds") or 0),
                    )
                except (TypeError, ValueError):
                    pass
            status = state["status"]
            if not prev:
                full_due_ids.add(match_id)
                continue

            prev_status = str(prev.get("status") or "").upper()
            last_raw = prev.get("last_pred_at")
            last_at = _parse_iso_utc(str(last_raw)) if last_raw else None
            age = (now_utc - last_at) if last_at else None

            if status in ("IN_PLAY", "PAUSED", "EXTRA_TIME", "PENALTIES"):
                # Every live phase, including extra time and penalties, must enter the full event/probability pipeline.
                full_due_ids.add(match_id)
            elif status == "FINISHED":
                if prev_status != "FINISHED":
                    full_due_ids.add(match_id)
                elif not bool(prev.get("is_learned")) and (age is None or age >= timedelta(minutes=10)):
                    # The fast facts lane may have written FINISHED before this scheduler
                    # sees the transition. Still run the FULLTIME snapshot path before learning.
                    full_due_ids.add(match_id)
                    retry_pending_ids.add(match_id)
            elif status == "SCHEDULED":
                match_at = _parse_iso_utc(state["match_date"], now_utc + timedelta(days=1))
                mins_to_ko = (match_at - now_utc).total_seconds() / 60.0
                in_refresh_horizon = (
                    now_utc < match_at <= now_utc + _DFIS_MODEL_REFRESH_HORIZON
                )
                held_for_model_refresh = (
                    match_id in _DFIS_MODEL_REFRESH_PENDING_IDS
                    and match_id not in selected_model_refresh_ids
                )
                held_for_initial_version_scan = (
                    (
                        model_refresh_scan_due
                        or has_live_matches
                    )
                    and bool(prev and prev.get("last_pred_at"))
                    and in_refresh_horizon
                )
                if (
                    not held_for_model_refresh
                    and not held_for_initial_version_scan
                    and (age is None or age >= timedelta(hours=6))
                ):
                    # Keep the normal six-hour prematch initialization/cycle.
                    full_due_ids.add(match_id)
                # XI checks are handled by a lightweight, bounded probe below.
                # They do not load the historical model dataset or create snapshots
                # unless an official lineup is actually present.

        # Also retry finished/unlearned records that ESPN no longer lists on today's scoreboard,
        # but cap retries at one attempt per 10 minutes using the existing last_pred_at field.
        for match_id, prev in state_map.items():
            if match_id in event_records:
                continue
            if str(prev.get("status") or "").upper() != "FINISHED" or bool(prev.get("is_learned")):
                continue
            last_raw = prev.get("last_pred_at")
            last_at = _parse_iso_utc(str(last_raw)) if last_raw else None
            if last_at is None or now_utc - last_at >= timedelta(minutes=10):
                retry_pending_ids.add(match_id)

        # Dedicated lightweight XI polling: one summary request per eligible
        # fixture, at most four fixtures per scheduler pass and two concurrent
        # requests. A failed/empty response is throttled for one minute; successful
        # XI detection joins the normal prediction path exactly once.
        lineup_candidates = []
        for match_id, item in event_records.items():
            state = item.get("state") or {}
            if state.get("status") != "SCHEDULED":
                continue
            kickoff = _parse_iso_utc(str(state.get("match_date") or ""), now_utc + timedelta(days=1))
            mins_to_ko = (kickoff - now_utc).total_seconds() / 60.0
            prev = state_map.get(match_id) or {}
            # The report decision is based on whether an automatic LINEUP snapshot
            # exists, not matches_history.lineup_confirmed: that flag can already be
            # true after a six-hour report that merely consumed XI data.
            # Poll official XI only during the final hour. Once the dedicated
            # LINEUP snapshot exists, the batch check below removes this fixture
            # from minute polling and the normal prematch cadence remains in force.
            if not (0 < mins_to_ko <= 60):
                continue
            last_probe_at = _LINEUP_PROBE_LAST_AT.get(match_id)
            if last_probe_at is None or now_utc - last_probe_at >= _LINEUP_PROBE_INTERVAL:
                lineup_candidates.append((
                    last_probe_at or datetime.min.replace(tzinfo=timezone.utc),
                    kickoff, match_id, item
                ))

        # A lineup being present in matches_history is not proof that its dedicated
        # AI report was generated. Check the idempotency key on snapshots instead,
        # so a PREMATCH_CYCLE snapshot with lineup_confirmed=true cannot suppress
        # the later LINEUP report. This is one bounded batch lookup, not per-match I/O.
        if lineup_candidates:
            lineup_match_ids = [
                str(row[2]) for row in lineup_candidates if str(row[2]).strip()
            ]
            # ESPN match IDs are normalized to the safe espn_<digits> form.
            # Let httpx encode the PostgREST filter once; pre-quoting here would
            # double-encode percent signs and make the batch lookup miss.
            encoded_ids = ",".join(lineup_match_ids)
            lineup_report_resp = await client.get(
                f"{SUPABASE_URL}/rest/v1/prediction_snapshots",
                params={
                    "select": "match_id",
                    "match_id": f"in.({encoded_ids})",
                    "top_scores->_dfis_meta->>auto_dedupe_key": "eq.prematch_lineup",
                    "limit": str(len(lineup_match_ids) + 1),
                },
                headers=supa_headers(),
            )
            lineup_report_resp.raise_for_status()
            reported_lineup_ids = {
                str(row.get("match_id") or "")
                for row in lineup_report_resp.json()
                if row.get("match_id")
            }
            lineup_candidates = [
                row for row in lineup_candidates if str(row[2]) not in reported_lineup_ids
            ]

        # Oldest unreported probe first prevents later fixtures from starving.
        # The cap bounds ESPN traffic and the subsequent full model pass.
        lineup_candidates.sort(key=lambda row: (row[0], row[1]))
        selected_lineup_candidates = lineup_candidates[:4]
        # Bound the process-local throttle map. Old fixtures are no longer eligible
        # for lineup probes, so entries older than 24h can safely be discarded.
        if len(_LINEUP_PROBE_LAST_AT) > 2000:
            cutoff = now_utc - timedelta(hours=24)
            for stale_id, probed_at in list(_LINEUP_PROBE_LAST_AT.items()):
                if probed_at < cutoff:
                    _LINEUP_PROBE_LAST_AT.pop(stale_id, None)
        for _last_probe, _kickoff, match_id, _item in selected_lineup_candidates:
            _LINEUP_PROBE_LAST_AT[match_id] = now_utc
        lineup_sem = asyncio.Semaphore(2)

        async def _probe_lineup(candidate):
            _last_at, _kickoff, match_id, item = candidate
            raw_id = str((item.get("event") or {}).get("id") or "")
            slug = str(item.get("league_slug") or "")
            if not raw_id.isdigit() or not slug:
                return match_id, None, False
            async with lineup_sem:
                try:
                    response = await client.get(
                        f"{ESPN_BASE}/{slug}/summary?event={raw_id}",
                        timeout=7.0, headers=ESPN_HEADERS,
                    )
                    if response.status_code != 200:
                        return match_id, None, False
                    payload = response.json()
                    event_payload = item.get("event") or {}
                    competitions = event_payload.get("competitions") or []
                    competitors = (
                        (competitions[0].get("competitors") or [])
                        if competitions and isinstance(competitions[0], dict) else []
                    )
                    home_team_payload = next(
                        (
                            competitor.get("team") or {}
                            for competitor in competitors
                            if isinstance(competitor, dict)
                            and competitor.get("homeAway") == "home"
                        ),
                        (competitors[0].get("team") or {})
                        if competitors and isinstance(competitors[0], dict) else {},
                    )
                    home_team_id = str(home_team_payload.get("id") or "")
                    stats = extract_all_boxscore_stats(payload, home_team_id)
                    return match_id, payload, bool(stats.get("lineup_confirmed"))
                except Exception as exc:
                    print("[LINEUP_PROBE_ERROR]", {
                        "match_id": match_id,
                        "error": f"{type(exc).__name__}: {str(exc)[:140]}",
                    }, flush=True)
                    return match_id, None, False

        if selected_lineup_candidates:
            probe_results = await asyncio.gather(*[
                _probe_lineup(candidate) for candidate in selected_lineup_candidates
            ])
            for match_id, summary_payload, confirmed in probe_results:
                if confirmed and summary_payload is not None:
                    lineup_poll_ids.add(match_id)
                    lineup_summary_cache[match_id] = summary_payload
                    full_due_ids.add(match_id)
                    print("[LINEUP_PROBE_CONFIRMED]", {
                        "match_id": match_id,
                        "kickoff_minutes": round(
                            ((_parse_iso_utc(
                                str(event_records[match_id]["state"].get("match_date") or ""),
                                now_utc,
                            ) - now_utc).total_seconds() / 60.0), 1
                        ),
                    }, flush=True)

        full_due_ids.update(retry_pending_ids)

        # Phase 2: lightweight schedule synchronization for fixtures that do not need a model run.
        # This keeps new scores/statuses visible without loading snapshots, ratings or ML archives.
        lightweight_rows = []
        for match_id, item in event_records.items():
            # Persist provider facts for every fixture before any expensive model,
            # lineup-detail or post-match learning work. A due prediction must not
            # delay the visible score/status/clock facts it was triggered by.
            state = item["state"]
            prev = state_map.get(match_id)
            if prev:
                previous_status = str(prev.get("status") or "").upper()
                incoming_status = str(state.get("status") or "").upper()
                # A stale/late ESPN scoreboard response must not roll a confirmed
                # live or completed match back to SCHEDULED, nor lower a score.
                if (
                    incoming_status == "SCHEDULED"
                    and previous_status in ("IN_PLAY", "PAUSED", "EXTRA_TIME", "PENALTIES", "FINISHED")
                ):
                    state["status"] = previous_status
                try:
                    state["home_score"] = max(
                        int(state.get("home_score") or 0),
                        int(prev.get("home_score") or 0),
                    )
                    state["away_score"] = max(
                        int(state.get("away_score") or 0),
                        int(prev.get("away_score") or 0),
                    )
                except (TypeError, ValueError):
                    pass
            changed = not prev or any(
                str(prev.get(key) if prev else None) != str(state.get(key))
                for key in ("match_date", "status", "home_score", "away_score")
            ) or any(
                state.get(key) and str(prev.get(key) if prev else None) != str(state.get(key))
                for key in ("home_logo_url", "away_logo_url", "league_logo_url", "round_label")
            ) or (
                state.get("_round_label_verified")
                and str((prev or {}).get("round_label") or "") != str(state.get("round_label") or "")
            )
            if changed:
                row = {
                    key: state[key]
                    for key in (
                        "match_id", "league", "round_label", "match_date", "home_team", "away_team",
                        "status", "home_score", "away_score",
                    )
                }
                # Never erase a previously confirmed round when a later scoreboard
                # payload omits optional tournament metadata.
                row["round_label"] = (
                    state.get("round_label")
                    if state.get("_round_label_verified")
                    else state.get("round_label") or (prev or {}).get("round_label")
                )
                # PostgREST bulk upserts require identical object keys in every row.
                # Preserve any existing URL when this fixture has no provider logo.
                for logo_key in ("home_logo_url", "away_logo_url", "league_logo_url"):
                    logo_value = state.get(logo_key) or (prev or {}).get(logo_key)
                    row[logo_key] = logo_value or None
                lightweight_rows.append(row)

        if lightweight_rows:
            light_headers = dict(supa_headers())
            light_headers["Prefer"] = "resolution=merge-duplicates,return=minimal"
            light_resp = await client.post(
                f"{SUPABASE_URL}/rest/v1/matches_history?on_conflict=match_id",
                headers=light_headers,
                json=lightweight_rows,
            )
            light_resp.raise_for_status()
            update_cached_match_rows(lightweight_rows)

        # Elo is refreshed independently of match prediction work. This check
        # must run before the scheduler-only early return, otherwise a newly
        # finished match could mark Elo dirty but no later tick would consume it.
        if global_elo_cache_needs_refresh(
            now_utc=now_utc,
            cache_at=_GLOBAL_ELO_CACHE_AT,
            dirty_at=_GLOBAL_ELO_DIRTY_AT,
            retry_at=_GLOBAL_ELO_CACHE_RETRY_AT,
            ttl=_GLOBAL_ELO_CACHE_TTL,
            debounce=_GLOBAL_ELO_REFRESH_DEBOUNCE,
        ):
            refreshed_elo = await load_global_elo_ratings(client)
            if refreshed_elo:
                if _DFIS_LIVE_DATA_CACHE is not None:
                    _DFIS_LIVE_DATA_CACHE[2]["_global_elo"] = refreshed_elo
                print("DFIS_GLOBAL_ELO_MATCH_REFRESH", {
                    "matches": int(refreshed_elo.get("matches_used") or 0),
                    "teams": int(refreshed_elo.get("rated_teams") or 0),
                    "dirty_at": _GLOBAL_ELO_DIRTY_AT.isoformat() if _GLOBAL_ELO_DIRTY_AT else None,
                    "cache_at": _GLOBAL_ELO_CACHE_AT.isoformat() if _GLOBAL_ELO_CACHE_AT else None,
                }, flush=True)

        if not full_due_ids and not model_refresh_scan_due:
            tick_summary = {
                "status": "ok" if not errors else "completed_with_errors",
                "time": now_utc.isoformat(),
                "scheduler_only": True,
                "heavy_data_loaded": bool(
                    nightly_maintenance_result
                    and nightly_maintenance_result.get("status") == "completed"
                ),
                "nightly_maintenance": nightly_maintenance_result,
                "team_registry": team_registry_summary,
                "matches_scanned": scanned_count,
                "triggered_count": 0,
                "error_count": len(errors),
                "errors_preview": [str(err)[:180] for err in errors[:3]],
            }
            print("DFIS_TICK_SUMMARY", tick_summary, flush=True)
            return tick_summary

        # Phase 3: only when a prematch six-hour window, lineup poll, live match or
        # post-match retry is due do we load the prediction/learning datasets.
        existing_matches, existing_snaps, ratings_map = await fetch_existing_data(client, use_cache=True)

        if model_refresh_scan_due:
            _DFIS_MODEL_REFRESH_TARGET_VERSION = ELO_VERSION
            _DFIS_MODEL_REFRESH_PENDING_IDS.clear()
            _DFIS_MODEL_REFRESH_ATTEMPT_AT.clear()
            scanned_existing = 0
            already_current = 0
            refresh_cutoff = now_utc + _DFIS_MODEL_REFRESH_HORIZON

            for refresh_match_id, refresh_item in event_records.items():
                refresh_state = (refresh_item or {}).get("state") or {}
                refresh_prev = state_map.get(refresh_match_id) or {}
                if (
                    str(refresh_state.get("status") or "").upper() != "SCHEDULED"
                    or not refresh_prev.get("last_pred_at")
                ):
                    continue
                refresh_kickoff = _parse_iso_utc(
                    str(refresh_state.get("match_date") or "")
                )
                if (
                    refresh_kickoff is None
                    or refresh_kickoff <= now_utc
                    or refresh_kickoff > refresh_cutoff
                ):
                    continue

                scanned_existing += 1
                automatic_snaps = get_auto_snapshots(
                    existing_snaps.get(refresh_match_id) or []
                )
                latest_snapshot = max(
                    automatic_snaps,
                    key=lambda snap: str(snap.get("created_at") or ""),
                    default=None,
                )
                latest_meta = get_snap_meta(latest_snapshot) if latest_snapshot else {}
                matchup_meta = latest_meta.get("opponent_matchup") or {}
                elo_meta = matchup_meta.get("global_elo") or {}
                stored_elo_version = str(elo_meta.get("version") or "")

                if stored_elo_version != ELO_VERSION:
                    _DFIS_MODEL_REFRESH_PENDING_IDS.add(refresh_match_id)
                else:
                    already_current += 1
                    last_at = _parse_iso_utc(str(refresh_prev.get("last_pred_at") or ""))
                    if last_at is None or now_utc - last_at >= timedelta(hours=6):
                        full_due_ids.add(refresh_match_id)

            selected_batch = []
            expired_ids = []
            refresh_interval_open = (
                _DFIS_MODEL_REFRESH_LAST_STARTED_AT is None
                or now_utc - _DFIS_MODEL_REFRESH_LAST_STARTED_AT >= _DFIS_MODEL_REFRESH_MIN_INTERVAL
            )
            if refresh_interval_open:
                selected_batch, expired_ids = select_model_refresh_batch(
                    pending_ids=_DFIS_MODEL_REFRESH_PENDING_IDS,
                    event_records=event_records,
                    state_map=state_map,
                    attempted_at=_DFIS_MODEL_REFRESH_ATTEMPT_AT,
                    now_utc=now_utc,
                    batch_size=_DFIS_MODEL_REFRESH_BATCH_SIZE,
                )
            _DFIS_MODEL_REFRESH_PENDING_IDS.difference_update(expired_ids)
            selected_model_refresh_ids = set(selected_batch)
            full_due_ids.update(selected_model_refresh_ids)
            print("DFIS_MODEL_VERSION_REFRESH_SCAN", {
                "target_version": ELO_VERSION,
                "scheduled_with_saved_predictions": scanned_existing,
                "already_current": already_current,
                "stale_pending": len(_DFIS_MODEL_REFRESH_PENDING_IDS),
                "selected_this_tick": sorted(selected_model_refresh_ids),
                "batch_size": _DFIS_MODEL_REFRESH_BATCH_SIZE,
                "minimum_interval_seconds": int(_DFIS_MODEL_REFRESH_MIN_INTERVAL.total_seconds()),
                "horizon_hours": int(_DFIS_MODEL_REFRESH_HORIZON.total_seconds() // 3600),
            }, flush=True)

        print(
            "DFIS_TICK_LOADED",
            {
                "reason": "scheduled_or_live_update_due",
                "due_matches": len(full_due_ids),
                "matches": len(existing_matches),
                "snapshots_matches": len(existing_snaps),
                "snapshots_total": sum(len(v) for v in existing_snaps.values()),
                "ratings": max(0, len(ratings_map) - 2),
            },
            flush=True,
        )

        # Only retry learning records whose 10-minute retry gate has elapsed.
        pending_finished = [
            row for row in finished_matches_pending_learning(existing_matches.values())
            if str(row.get("match_id") or "") in retry_pending_ids
        ]

        def _yield_tick_for_manual_update():
            summary = {
                "status": "yielded_to_manual",
                "time": now_utc.isoformat(),
                "scheduler_only": False,
                "heavy_data_loaded": True,
                "matches_scanned": scanned_count,
                "due_matches": len(full_due_ids),
                "triggered_count": len(triggered_events),
                "postmatch_learning_retry_count": len(postmatch_learning_results),
                "error_count": len(errors),
                "errors_preview": [str(err)[:180] for err in errors[:3]],
            }
            print("DFIS_TICK_YIELDED_TO_MANUAL", summary, flush=True)
            return summary

        # Deferred until urgent match facts and live updates are persisted.

        # Probe every live fixture for concrete events and material box-score deltas
        # before choosing expensive model jobs. Without this pass, fixtures deferred
        # by the routine-model budget would also be deferred from event discovery.
        live_event_summary_cache: Dict[str, Dict[str, Any]] = {}
        live_event_probe_reasons: Dict[str, Dict[str, Any]] = {}
        live_event_probe_sem = asyncio.Semaphore(4)
        live_event_counter_keys = (
            "shots_h", "shots_a", "sot_h", "sot_a",
            "corners_h", "corners_a", "saves_h", "saves_a",
            "fouls_h", "fouls_a", "yellow_h", "yellow_a",
            "red_h", "red_a", "offsides_h", "offsides_a",
        )

        async def _probe_one_live_fixture(match_id: str):
            item = event_records.get(match_id) or {}
            state = item.get("state") or {}
            status = str(state.get("status") or "").upper()
            if status not in ("IN_PLAY", "PAUSED", "EXTRA_TIME", "PENALTIES"):
                return match_id, None, None
            event_payload = item.get("event") or {}
            raw_id = str(event_payload.get("id") or "")
            slug = str(item.get("league_slug") or "")
            competitions = event_payload.get("competitions") or []
            if not raw_id.isdigit() or not slug or not competitions:
                return match_id, None, None
            comp = competitions[0] if isinstance(competitions[0], dict) else {}
            competitors = comp.get("competitors") or []
            home_comp = next(
                (row for row in competitors if row.get("homeAway") == "home"),
                competitors[0] if competitors else {},
            )
            away_comp = next(
                (row for row in competitors if row.get("homeAway") == "away"),
                competitors[1] if len(competitors) > 1 else {},
            )
            home_team = (home_comp.get("team") or {}).get("displayName") or "主队"
            away_team = (away_comp.get("team") or {}).get("displayName") or "客队"
            home_team_id = str((home_comp.get("team") or {}).get("id") or "")
            try:
                async with live_event_probe_sem:
                    response = await client.get(
                        f"{ESPN_BASE}/{slug}/summary?event={raw_id}",
                        timeout=7.0,
                        headers=ESPN_HEADERS,
                    )
                if response.status_code != 200:
                    return match_id, None, f"HTTP_{response.status_code}"
                summary = response.json()
                live_event_summary_cache[match_id] = summary
                stats = extract_all_boxscore_stats(summary, home_team_id)
                concrete_events = extract_concrete_events(
                    summary, home_team_id, home_team, away_team
                )
                match_snaps = existing_snaps.get(match_id) or []
                last_snap = match_snaps[-1] if match_snaps else None
                prev_meta = get_snap_meta(last_snap) if last_snap else {}
                seen_uids = set(prev_meta.get("seen_event_uids") or [])
                reported_keys = reported_event_identity_keys(match_snaps)
                historical_unreported = unreported_events_from_snapshots(match_snaps)
                candidates = {}
                for event in concrete_events + historical_unreported:
                    identity = event_identity_key(event)
                    if not identity or identity in reported_keys:
                        continue
                    uid = str(event.get("uid") or "")
                    if uid in seen_uids and event not in historical_unreported:
                        continue
                    candidates[identity] = event

                summary_header = summary.get("header") or {}
                summary_competitions = summary_header.get("competitions") or []
                summary_comp = (
                    summary_competitions[0]
                    if summary_competitions and isinstance(summary_competitions[0], dict)
                    else comp
                )
                summary_status_obj = (
                    summary_header.get("status")
                    or summary_comp.get("status")
                    or event_payload.get("status")
                    or {}
                )
                try:
                    probe_minute, probe_clock = parse_clock_info(summary_status_obj, status)
                except Exception:
                    probe_minute = int(state.get("clock_minute") or 0)
                    probe_clock = str(state.get("clock_label") or "")
                candidates_yellow = synthesize_yellow_card_events(
                    stats=stats,
                    prev_meta=prev_meta,
                    minute=probe_minute,
                    clock_label=probe_clock,
                    existing_events=concrete_events + historical_unreported,
                )
                for event in candidates_yellow:
                    identity = event_identity_key(event)
                    if identity and identity not in reported_keys:
                        candidates[identity] = event

                summary_competitors = summary_comp.get("competitors") or []
                summary_home = next(
                    (row for row in summary_competitors if row.get("homeAway") == "home"),
                    {},
                )
                summary_away = next(
                    (row for row in summary_competitors if row.get("homeAway") == "away"),
                    {},
                )
                def _safe_score(value, fallback):
                    try:
                        return int(value)
                    except (TypeError, ValueError):
                        return int(fallback or 0)
                current_home = _safe_score(summary_home.get("score"), state.get("home_score"))
                current_away = _safe_score(summary_away.get("score"), state.get("away_score"))
                snapshot_home = prev_meta.get("home_score", current_home)
                snapshot_away = prev_meta.get("away_score", current_away)
                try:
                    score_changed = (
                        int(current_home) != int(snapshot_home)
                        or int(current_away) != int(snapshot_away)
                    )
                except (TypeError, ValueError):
                    score_changed = True

                previous_state = state_map.get(match_id) or {}
                status_changed = (
                    str(previous_state.get("status") or "").upper() != status
                )
                changed_counters = []
                for key in live_event_counter_keys:
                    current_value = stats.get(key)
                    previous_value = prev_meta.get(key)
                    if current_value is None or previous_value is None:
                        continue
                    try:
                        if abs(float(current_value) - float(previous_value)) > 1e-9:
                            changed_counters.append(key)
                    except (TypeError, ValueError):
                        continue
                # Possession is continuous rather than a discrete event: only treat
                # a material swing (>=5 percentage points) as a model trigger.
                possession_swings = []
                for key in ("poss_h", "poss_a"):
                    current_value = stats.get(key)
                    previous_value = prev_meta.get(key)
                    if current_value is None or previous_value is None:
                        continue
                    try:
                        if abs(float(current_value) - float(previous_value)) >= 5.0:
                            possession_swings.append(key)
                    except (TypeError, ValueError):
                        continue

                reasons = []
                if candidates:
                    reasons.append("key_event")
                if score_changed:
                    reasons.append("score_change")
                if changed_counters:
                    reasons.append("boxscore_counter")
                if possession_swings:
                    reasons.append("possession_swing")
                if status_changed:
                    reasons.append("status_change")
                if not last_snap:
                    reasons.append("missing_live_snapshot")
                if reasons:
                    live_event_probe_reasons[match_id] = {
                        "reasons": reasons,
                        "event_count": len(candidates),
                        "changed_counters": changed_counters,
                        "possession_swings": possession_swings,
                        "score": [current_home, current_away],
                    }
                return match_id, bool(reasons), None
            except Exception as exc:
                return match_id, None, f"{type(exc).__name__}: {str(exc)[:160]}"

        live_probe_ids = [
            match_id for match_id, item in event_records.items()
            if str(((item or {}).get("state") or {}).get("status") or "").upper()
            in ("IN_PLAY", "PAUSED", "EXTRA_TIME", "PENALTIES")
        ]
        probe_results = await asyncio.gather(*[
            _probe_one_live_fixture(match_id) for match_id in live_probe_ids
        ])
        live_probe_errors = []
        for probed_id, _is_urgent, probe_error in probe_results:
            if probe_error:
                live_probe_errors.append({
                    "match_id": probed_id,
                    "error": probe_error,
                })
        print("DFIS_LIVE_EVENT_PROBE_SUMMARY", {
            "scanned": len(live_probe_ids),
            "urgent": len(live_event_probe_reasons),
            "summary_cached": len(live_event_summary_cache),
            "concurrency": 4,
            "errors": len(live_probe_errors),
            "error_preview": live_probe_errors[:3],
        }, flush=True)

        # Process the most time-sensitive facts first. All scoreboard facts have
        # already been persisted above, so this ordering only prioritizes expensive
        # detail/prediction work; it does not change model inputs or update cadence.
        def _due_match_priority(match_id: str):
            item = event_records.get(match_id) or {}
            state = item.get("state") or {}
            prev = state_map.get(match_id) or {}
            status = str(state.get("status") or "").upper()
            prev_status = str(prev.get("status") or "").upper()
            # The fast facts lane may already have written the new score into
            # matches_history before this model scheduler runs. Compare against
            # the last probability snapshot as well, or urgent goal updates lose
            # their priority precisely because the lightweight lane did its job.
            score_changed = (
                str(state.get("home_score")) != str(prev.get("home_score"))
                or str(state.get("away_score")) != str(prev.get("away_score"))
            )
            match_snaps = existing_snaps.get(match_id) or []
            last_snap = match_snaps[-1] if match_snaps else None
            last_meta = get_snap_meta(last_snap) if last_snap else {}
            try:
                snapshot_score_changed = (
                    int(state.get("home_score") or 0) != int(last_meta.get("home_score"))
                    or int(state.get("away_score") or 0) != int(last_meta.get("away_score"))
                )
            except (TypeError, ValueError):
                snapshot_score_changed = bool(last_snap)
            status_changed = status != prev_status
            if score_changed or snapshot_score_changed or status_changed:
                return (0, match_id)
            if match_id in lineup_poll_ids:
                return (1, match_id)
            if status in ("IN_PLAY", "PAUSED", "EXTRA_TIME", "PENALTIES"):
                return (2, match_id)
            if status == "FINISHED":
                return (3, match_id)
            return (4, match_id)

        # Live fixtures must not be processed one-by-one: a busy slate of 15-25
        # simultaneous matches otherwise makes the first match wait behind every
        # earlier model/summary call and pushes the 15-minute checkpoints past due.
        # Run only live fixtures in small bounded batches. Each worker mutates
        # only its own match_id entry in the shared working maps, preserving the
        # daily cache write-through behavior while avoiding cross-match contention.
        ordered_due_ids = sorted(full_due_ids, key=_due_match_priority)
        live_due_ids = [
            match_id for match_id in ordered_due_ids
            if str(((event_records.get(match_id) or {}).get("state") or {}).get("status") or "").upper()
            in ("IN_PLAY", "PAUSED", "EXTRA_TIME", "PENALTIES")
        ]
        # Goal/score changes are urgent and must never sit behind routine 15-minute
        # refreshes. The lightweight facts lane can update matches_history first,
        # so compare provider score against the last persisted probability snapshot.
        def _has_unpriced_score_change(match_id: str) -> bool:
            state = (event_records.get(match_id) or {}).get("state") or {}
            match_snaps = existing_snaps.get(match_id) or []
            last_snap = match_snaps[-1] if match_snaps else None
            if not last_snap:
                return True
            meta = get_snap_meta(last_snap)
            try:
                return (
                    int(state.get("home_score") or 0) != int(meta.get("home_score"))
                    or int(state.get("away_score") or 0) != int(meta.get("away_score"))
                )
            except (TypeError, ValueError):
                return True

        urgent_live_due_ids = [
            match_id for match_id in live_due_ids
            if (
                _has_unpriced_score_change(match_id)
                or match_id in live_event_probe_reasons
            )
        ]
        routine_live_due_ids = [
            match_id for match_id in live_due_ids
            if match_id not in set(urgent_live_due_ids)
        ]
        # Drain every detected key event first, then include every routine live
        # fixture. Bounded four-wide batches limit simultaneous expensive work
        # without dropping matches 5-10 from the live update queue.
        live_batch_size = 4
        live_batches = build_live_update_batches(
            urgent_live_due_ids,
            routine_live_due_ids,
            batch_size=live_batch_size,
        )
        live_due_ids = [match_id for batch in live_batches for match_id in batch]
        deferred_live_due_ids = []
        non_live_due_ids = [
            match_id for match_id in ordered_due_ids
            if match_id not in set(live_due_ids) and match_id not in set(deferred_live_due_ids)
        ]
        if has_live_matches:
            # Scheduled forecasts, including old-version refreshes, wait while
            # any live fixture is active. Finished transitions remain eligible.
            non_live_due_ids = [
                match_id for match_id in non_live_due_ids
                if str(((event_records.get(match_id) or {}).get("state") or {}).get("status") or "").upper()
                != "SCHEDULED"
            ]

        # Process the stalest pre-match predictions first. Sorting only by match
        # ID let newer cup fixtures occupy the head of the serialized queue while
        # older, overdue forecasts waited behind slow metadata/AI calls.
        def _non_live_due_priority(match_id: str):
            prev = state_map.get(match_id) or {}
            last_at = (
                _parse_iso_utc(str(prev.get("last_pred_at")))
                if prev.get("last_pred_at") else None
            )
            state = (event_records.get(match_id) or {}).get("state") or {}
            kickoff = _parse_iso_utc(
                str(state.get("match_date") or ""),
                now_utc + timedelta(days=1),
            )
            return (
                0 if match_id in _DFIS_MODEL_REFRESH_PENDING_IDS else 1,
                0 if last_at is None else 1,
                last_at.timestamp() if last_at is not None else 0.0,
                kickoff.timestamp(),
                match_id,
            )

        non_live_due_ids.sort(key=_non_live_due_priority)
        print("DFIS_NON_LIVE_QUEUE_ORDER", {
            "count": len(non_live_due_ids),
            "model_refresh_count": sum(
                1 for match_id in non_live_due_ids
                if match_id in _DFIS_MODEL_REFRESH_PENDING_IDS
            ),
            "oldest_first": [
                {
                    "match_id": match_id,
                    "model_refresh": match_id in _DFIS_MODEL_REFRESH_PENDING_IDS,
                    "last_pred_at": (state_map.get(match_id) or {}).get("last_pred_at"),
                    "kickoff": ((event_records.get(match_id) or {}).get("state") or {}).get("match_date"),
                }
                for match_id in non_live_due_ids[:12]
            ],
        }, flush=True)

        print("DFIS_LIVE_CAPACITY_PLAN", {
            "active_live_matches": sum(
                1 for item in event_records.values()
                if str(((item or {}).get("state") or {}).get("status") or "").upper()
                in ("IN_PLAY", "PAUSED", "EXTRA_TIME", "PENALTIES")
            ),
            "urgent_event_updates": len(urgent_live_due_ids),
            "routine_updates": len(routine_live_due_ids),
            "queued_for_live_update": len(live_due_ids),
            "batch_size": live_batch_size,
            "batch_count": len(live_batches),
            "prematch_refresh_paused": bool(has_live_matches),
        }, flush=True)

        async def _run_one_live_match(match_id: str):
            item = event_records.get(match_id)
            if not item:
                return None, None
            try:
                triggered = await execute_single_match_update(
                    client=client,
                    now_utc=now_utc,
                    league_slug=item["league_slug"],
                    league_cn=item["league_cn"],
                    ev=item["event"],
                    prefetched_summary=(
                        lineup_summary_cache.get(match_id)
                        or live_event_summary_cache.get(match_id)
                    ),
                    existing_matches=existing_matches,
                    existing_snaps=existing_snaps,
                    is_manual_force=False,
                    override_mode=None,
                    ratings_map=ratings_map,
                    force_lineup_poll=(match_id in lineup_poll_ids),
                )
                logo_patch = {
                    key: item["state"][key]
                    for key in ("home_logo_url", "away_logo_url", "league_logo_url")
                    if item.get("state", {}).get(key)
                }
                if logo_patch:
                    logo_resp = await client.patch(
                        f"{SUPABASE_URL}/rest/v1/matches_history?match_id=eq.{match_id}",
                        headers=supa_headers(),
                        json=logo_patch,
                    )
                    logo_resp.raise_for_status()
                return triggered, None
            except Exception as exc:
                return None, f"event {match_id} err: {type(exc).__name__}: {exc}"

        for batch_index, batch in enumerate(live_batches, start=1):
            if _match_update_gate.manual_pending:
                return _yield_tick_for_manual_update()
            batch_started_at = datetime.now(timezone.utc)
            print("DFIS_LIVE_BATCH_START", {
                "batch": batch_index,
                "batch_size": len(batch),
                "live_due_total": len(live_due_ids),
                "live_batch_count": len(live_batches),
                "concurrency_limit": live_batch_size,
                "match_ids": batch,
                "urgent_event_reasons": {
                    match_id: live_event_probe_reasons[match_id]
                    for match_id in batch if match_id in live_event_probe_reasons
                },
            }, flush=True)
            batch_results = await asyncio.gather(*[
                _run_one_live_match(match_id) for match_id in batch
            ])
            batch_triggered = 0
            batch_errors = 0
            for triggered, error in batch_results:
                if triggered:
                    triggered_events.append(triggered)
                    batch_triggered += 1
                if error:
                    errors.append(error)
                    batch_errors += 1
            print("DFIS_LIVE_BATCH_DONE", {
                "batch": batch_index,
                "triggered": batch_triggered,
                "errors": batch_errors,
                "elapsed_seconds": round(
                    (datetime.now(timezone.utc) - batch_started_at).total_seconds(), 2
                ),
            }, flush=True)

        # Scheduled/finished work remains serialized: finished-match learning can
        # update shared rating state and must retain its established ordering.
        # A single slow provider/AI call must not stall every other overdue fixture.
        for queue_index, match_id in enumerate(non_live_due_ids, start=1):
            if _match_update_gate.manual_pending:
                return _yield_tick_for_manual_update()
            item = event_records.get(match_id)
            if not item:
                continue
            match_started_at = datetime.now(timezone.utc)
            if match_id in _DFIS_MODEL_REFRESH_PENDING_IDS:
                _DFIS_MODEL_REFRESH_LAST_STARTED_AT = match_started_at
            match_state = item.get("state") or {}
            print("DFIS_NON_LIVE_MATCH_START", {
                "queue_index": queue_index,
                "queue_total": len(non_live_due_ids),
                "match_id": match_id,
                "home": match_state.get("home_team"),
                "away": match_state.get("away_team"),
                "status": match_state.get("status"),
                "last_pred_at": (state_map.get(match_id) or {}).get("last_pred_at"),
            }, flush=True)
            try:
                triggered = await asyncio.wait_for(
                    execute_single_match_update(
                        client=client,
                        now_utc=now_utc,
                        league_slug=item["league_slug"],
                        league_cn=item["league_cn"],
                        ev=item["event"],
                        prefetched_summary=lineup_summary_cache.get(match_id),
                        existing_matches=existing_matches,
                        existing_snaps=existing_snaps,
                        is_manual_force=False,
                        override_mode=None,
                        ratings_map=ratings_map,
                        force_lineup_poll=(match_id in lineup_poll_ids),
                        force_prematch_refresh=(match_id in _DFIS_MODEL_REFRESH_PENDING_IDS),
                    ),
                    timeout=180.0,
                )
                if triggered:
                    if not triggered.get("model_refresh_deduped"):
                        triggered_events.append(triggered)
                    if match_id in _DFIS_MODEL_REFRESH_PENDING_IDS:
                        _DFIS_MODEL_REFRESH_PENDING_IDS.discard(match_id)
                        _DFIS_MODEL_REFRESH_ATTEMPT_AT.pop(match_id, None)
                        print(
                            "DFIS_MODEL_VERSION_REFRESH_ALREADY_PERSISTED"
                            if triggered.get("model_refresh_deduped")
                            else "DFIS_MODEL_VERSION_REFRESH_DONE",
                            {
                                "match_id": match_id,
                                "remaining": len(_DFIS_MODEL_REFRESH_PENDING_IDS),
                            },
                            flush=True,
                        )
                elif match_id in _DFIS_MODEL_REFRESH_PENDING_IDS:
                    _DFIS_MODEL_REFRESH_ATTEMPT_AT[match_id] = now_utc
                logo_patch = {
                    key: item["state"][key]
                    for key in ("home_logo_url", "away_logo_url", "league_logo_url")
                    if item.get("state", {}).get(key)
                }
                if logo_patch:
                    logo_resp = await client.patch(
                        f"{SUPABASE_URL}/rest/v1/matches_history?match_id=eq.{match_id}",
                        headers=supa_headers(),
                        json=logo_patch,
                    )
                    logo_resp.raise_for_status()
                print("DFIS_NON_LIVE_MATCH_DONE", {
                    "queue_index": queue_index,
                    "match_id": match_id,
                    "triggered": bool(triggered),
                    "elapsed_seconds": round(
                        (datetime.now(timezone.utc) - match_started_at).total_seconds(), 2
                    ),
                }, flush=True)
            except asyncio.TimeoutError:
                if match_id in _DFIS_MODEL_REFRESH_PENDING_IDS:
                    _DFIS_MODEL_REFRESH_ATTEMPT_AT[match_id] = now_utc
                errors.append(
                    f"event {match_id} timed out after 180 seconds; continuing the due queue"
                )
                print("DFIS_NON_LIVE_MATCH_TIMEOUT", {
                    "queue_index": queue_index,
                    "match_id": match_id,
                    "timeout_seconds": 180,
                }, flush=True)
            except Exception as exc:
                if match_id in _DFIS_MODEL_REFRESH_PENDING_IDS:
                    _DFIS_MODEL_REFRESH_ATTEMPT_AT[match_id] = now_utc
                errors.append(f"event {match_id} err: {type(exc).__name__}: {exc}")
                print("DFIS_NON_LIVE_MATCH_ERROR", {
                    "queue_index": queue_index,
                    "match_id": match_id,
                    "error": f"{type(exc).__name__}: {str(exc)[:220]}",
                }, flush=True)

        # Lower-priority post-match learning retries run only after current
        # scoreboard facts, urgent events and due live match updates are handled.
        for finished_row in (pending_finished if not has_live_matches else []):
            if _match_update_gate.manual_pending:
                return _yield_tick_for_manual_update()
            match_id = str(finished_row["match_id"])
            match_snaps = existing_snaps.get(match_id) or []
            try:
                result = await persist_learned_match(
                    client=client,
                    match_row=finished_row,
                    snaps=match_snaps,
                    ratings_map=ratings_map,
                )
                print("DFIS_POSTMATCH_RESULT", {"match_id": match_id, "result": result}, flush=True)
                if result:
                    postmatch_learning_results.append(result)
            except Exception as exc:
                errors.append(f"postmatch learning retry {match_id} err: {type(exc).__name__}: {exc}")
            finally:
                # A failed/missing-data retry is throttled too; it will be retried after 10 minutes.
                try:
                    await client.patch(
                        f"{SUPABASE_URL}/rest/v1/matches_history?match_id=eq.{match_id}",
                        headers=supa_headers(),
                        json={"last_pred_at": now_utc.isoformat()},
                    )
                except Exception as patch_exc:
                    errors.append(f"learning retry throttle {match_id} err: {type(patch_exc).__name__}")

        # Do not start optional maintenance while a manual update is queued.
        if _match_update_gate.manual_pending:
            return _yield_tick_for_manual_update()

        # Backfill recent player rows only on a real model/learning pass, never on
        # scheduler-only ticks. Each match has its own six-hour attempt cooldown.
        player_backfill_result = (
            await backfill_recent_player_performances(
                client=client,
                now_utc=now_utc,
                existing_matches=existing_matches,
                existing_snaps=existing_snaps,
                ratings_map=ratings_map,
            )
            if not has_live_matches
            else {"attempted": 0, "collected_matches": 0, "player_rows": 0, "failed": 0}
        )
        if player_backfill_result.get("attempted"):
            print("DFIS_PLAYER_PERFORMANCE_BACKFILL", {
                "attempted": player_backfill_result.get("attempted"),
                "collected_matches": player_backfill_result.get("collected_matches"),
                "player_rows": player_backfill_result.get("player_rows"),
                "failed": player_backfill_result.get("failed"),
            }, flush=True)

        # Any pending match first seen on this tick but omitted from scoreboard execution
        # remains in the next 10-minute retry window; no large response body is returned.
        tick_summary = {
            "status": "ok" if not errors else "completed_with_errors",
            "time": now_utc.isoformat(),
            "scheduler_only": False,
            "heavy_data_loaded": True,
            "nightly_maintenance": nightly_maintenance_result,
            "team_registry": team_registry_summary,
            "matches_scanned": scanned_count,
            "due_matches": len(full_due_ids),
            "triggered_count": len(triggered_events),
            "postmatch_learning_retry_count": len(postmatch_learning_results),
            "error_count": len(errors),
            "errors_preview": [str(err)[:180] for err in errors[:3]],
        }
        print("DFIS_TICK_SUMMARY", tick_summary, flush=True)
        return tick_summary


@app.get("/tick")
@app.post("/tick")
async def run_tick():
    global _DFIS_SCHEDULED_TICK_TASK, _DFIS_FAST_LIVE_FACT_TASK

    # Render Cron has a short HTTP response/size budget. Acknowledge the trigger
    # immediately, while the exact same scheduler pipeline continues in-process.
    # This does not move work to a slower cadence or alter match/model logic.
    current = _DFIS_SCHEDULED_TICK_TASK
    if current is not None and not current.done():
        # A long AI/metadata pass must not suppress live score polling. Run only
        # the small active-fixture summary lane while the main tick is occupied.
        fast_fact_sync = {"status": "already_running"}
        current_fast = _DFIS_FAST_LIVE_FACT_TASK
        if current_fast is None or current_fast.done():
            async def _run_fast_fact_sync():
                result = await _sync_active_match_facts()
                print("[DFIS_FAST_LIVE_FACT_SYNC_RESULT]", result, flush=True)
                return result

            _DFIS_FAST_LIVE_FACT_TASK = asyncio.create_task(
                _run_fast_fact_sync(), name="dfis-fast-live-fact-sync"
            )
            fast_fact_sync = {"status": "started"}
        return {
            "status": "already_running",
            "message": "Scheduled tick is still processing",
            "scoreboard_sync": fast_fact_sync,
        }

    async def _run_scheduled_tick():
        summary = await _run_tick_impl()
        print("DFIS_TICK_BACKGROUND_RESULT", {
            "status": str(summary.get("status") or "completed"),
            "time": summary.get("time"),
            "matches_scanned": int(summary.get("matches_scanned") or 0),
            "due_matches": int(summary.get("due_matches") or 0),
            "triggered_count": int(summary.get("triggered_count") or 0),
            "error_count": int(summary.get("error_count") or 0),
        }, flush=True)
        return summary

    async def _run_with_gate():
        result = await _match_update_gate.run_automatic(_run_scheduled_tick)
        if isinstance(result, dict) and result.get("status") in ("skipped", "paused_for_manual_update"):
            print("DFIS_TICK_NOT_STARTED", {
                "status": result.get("status"),
                "reason": "manual_update_or_existing_gate_lock",
            }, flush=True)
        return result

    task = asyncio.create_task(_run_with_gate(), name="dfis-scheduled-tick")
    _DFIS_SCHEDULED_TICK_TASK = task

    def _log_scheduled_tick_failure(done_task):
        try:
            exc = done_task.exception()
        except asyncio.CancelledError:
            print("DFIS_TICK_BACKGROUND_CANCELLED", flush=True)
            return
        if exc is not None:
            print("DFIS_TICK_BACKGROUND_ERROR", {
                "error": f"{type(exc).__name__}: {str(exc)[:240]}",
            }, flush=True)

    task.add_done_callback(_log_scheduled_tick_failure)
    return {
        "status": "accepted",
        "message": "Scheduled tick started",
    }


async def _repair_historical_logos_impl():
    """Run only the finished-match crest backfill; never run prediction or learning."""
    now_utc = datetime.now(timezone.utc)
    async with httpx.AsyncClient(timeout=90.0) as client:
        identity_context = await _load_team_identity_context(client)
        result = await _backfill_recent_historical_match_logos(
            client, identity_context, now_utc
        )
    return {
        "operation": "metadata_only_logo_repair",
        "prediction_changed": False,
        "learning_changed": False,
        **result,
    }


@app.get("/repair-historical-logos")
async def repair_historical_logos():
    return await _match_update_gate.run_manual(_repair_historical_logos_impl)
