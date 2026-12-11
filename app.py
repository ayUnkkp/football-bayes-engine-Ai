import os
import re
import html
import math
import json
import asyncio
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="DFIS Football Narrative Engine", version="3.6.0-audit-rev")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = os.getenv("SUPABASE_SERVICE_KEY") or os.getenv("SUPABASE_KEY", "")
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

ALL_SEARCH_LEAGUES = LEAGUES + EXTRA_LEAGUES
LEAGUE_CN_TO_SLUG = {cn: slug for slug, cn in ALL_SEARCH_LEAGUES}

ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
ESPN_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.espn.com/",
}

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


def clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, float(val)))


def _negbin_pmf(k: int, lam: float, r: float) -> float:
    """负二项分布（Gamma-Poisson 混合）概率质量 P(X = k)，Var(X) = lam + lam^2 / r"""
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
) -> float:
    """
    针对单方剩余进攻速率计算负二项离散度 r（r 越小尾部越肥）：
    结合本方预期节奏、比赛开放度与参数/赛况不确定性，避免强队高均值被错误放大成极端肥尾。
    """
    self_xg = max(0.15, float(lam_self_rem))
    opp_xg = max(0.15, float(lam_opp_rem))
    open_c = clamp(openness_score, 0.0, 1.0)
    unc_c = clamp(uncertainty_score, 0.0, 1.0)

    pace_pull = clamp((self_xg + 0.5 * opp_xg - 2.3) * 0.08, -0.10, 0.16)
    open_pull = (open_c - 0.50) * 0.34
    unc_pull = (unc_c - 0.35) * 0.22
    comp_pull = clamp((float(base_disp) - 0.12) * 0.90, -0.04, 0.18)

    overdispersion_phi = clamp(0.06 + comp_pull + pace_pull + open_pull + unc_pull, 0.03, 0.95)
    return round(clamp(1.0 / overdispersion_phi, 1.05, 25.0), 4)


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
) -> Tuple[float, float]:
    """独立估计（比赛开放程度 openness, 不确定性 uncertainty），均归一化到 [0, 1]"""
    prof = get_comp_profile(league_slug, league_cn)
    hf = home_form or {}
    af = away_form or {}
    st = box_stats or {}

    hist_goals_list = [
        float(x) for x in [hf.get("avg_gf"), hf.get("avg_ga"), af.get("avg_gf"), af.get("avg_ga")]
        if x is not None
    ]
    avg_hist_tot = (sum(hist_goals_list) / len(hist_goals_list) * 2.0) if hist_goals_list else 2.65
    goal_pace_term = clamp((avg_hist_tot - 2.0) / 2.2, 0.0, 1.0)

    shots_sum = float(st.get("shots_h") or 0) + float(st.get("shots_a") or 0)
    sot_sum = float(st.get("sot_h") or 0) + float(st.get("sot_a") or 0)
    shot_tempo_term = clamp(shots_sum * 0.025 + sot_sum * 0.05, 0.0, 0.5) if (shots_sum + sot_sum) > 0 else 0.0

    comp_open_term = 0.18 if prof["kind"] == "CUP" else (0.10 if prof["kind"] == "EURO" else 0.0)
    openness = clamp(0.32 + 0.45 * goal_pace_term + shot_tempo_term + comp_open_term, 0.10, 0.95)

    h_n = int(((ratings_map or {}).get(home_team) or {}).get("matches_learned") or 0)
    a_n = int(((ratings_map or {}).get(away_team) or {}).get("matches_learned") or 0)
    min_samples = min(h_n, a_n)
    sample_unc = clamp(1.0 - (min_samples / 12.0), 0.15, 0.90)

    rot_h = float((home_rot or {}).get("rotated_count") or 0)
    rot_a = float((away_rot or {}).get("rotated_count") or 0)
    rot_unc = clamp((rot_h + rot_a) / 14.0, 0.0, 0.45)

    inj_cnt = len(st.get("espn_injuries") or [])
    inj_unc = clamp(inj_cnt * 0.06, 0.0, 0.30)

    red_unc = 0.25 if (int(st.get("red_h") or 0) > 0 or int(st.get("red_a") or 0) > 0) else 0.0
    cup_unc = 0.12 if prof["kind"] == "CUP" else 0.0

    uncertainty = clamp(0.45 * sample_unc + 0.35 * rot_unc + inj_unc + red_unc + cup_unc, 0.08, 0.95)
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
    """共享比赛环境因子的相关性强度 gamma（0.05 ~ 0.60）"""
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


def _build_env_states(gamma: float) -> List[Tuple[float, float]]:
    raw_states = [
        (0.22, max(0.45, 1.0 - 0.55 * gamma)),
        (0.56, 1.0),
        (0.22, 1.0 + 0.55 * gamma),
    ]
    w_sum = sum(w for w, _ in raw_states)
    g_mean = sum(w * g for w, g in raw_states) / w_sum
    return [(w / w_sum, g / g_mean) for w, g in raw_states]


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
) -> Tuple[float, float, float, float, List[Tuple[int, int, int, int, float]]]:
    """
    统一生成归一化后的联合比分分布（dh, da, fh, fa, norm_prob），
    保证胜平负、8+ 互斥尾部、大小球与 BTTS 均来自同一份概率质量。
    """
    r_h = compute_dispersion_r(lam_h_rem, lam_a_rem, base_disp, openness_score, uncertainty_score)
    r_a = compute_dispersion_r(lam_a_rem, lam_h_rem, base_disp, openness_score, uncertainty_score)
    gamma = _compute_env_coupling_gamma(
        lam_h_rem=lam_h_rem,
        lam_a_rem=lam_a_rem,
        cur_h=cur_h,
        cur_a=cur_a,
        base_disp=base_disp,
        openness_score=openness_score,
        is_live=is_live,
    )
    env_states = _build_env_states(gamma)

    entries: List[Tuple[int, int, int, int, float]] = []
    raw_sum = 0.0

    for w_env, g_mult in env_states:
        lh_g = max(0.001, float(lam_h_rem) * g_mult)
        la_g = max(0.001, float(lam_a_rem) * g_mult)

        ph_list = [_negbin_pmf(dh, lh_g, r_h) for dh in range(max_add + 1)]
        pa_list = [_negbin_pmf(da, la_g, r_a) for da in range(max_add + 1)]

        for dh in range(max_add + 1):
            ph = ph_list[dh]
            for da in range(max_add + 1):
                pa = pa_list[da]
                tau = dc_tau(dh, da, lh_g, la_g) if (use_dc and cur_h == 0 and cur_a == 0) else 1.0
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
) -> Tuple[float, float, float, Dict[str, float], Dict[str, float]]:
    """
    计算胜平负、8x8 矩阵与严格互斥的尾部概率分组：
    - matrix_0_7：双侧最终进球均在 0..7
    - home_only_8plus：主队 >= 8 且客队 0..7
    - away_only_8plus：客队 >= 8 且主队 0..7
    - joint_8plus：双侧最终进球均 >= 8
    四者合计严格为 1.0。
    """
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
    )

    p_home = 0.0
    p_draw = 0.0
    p_away = 0.0
    raw_8x8: Dict[str, float] = {}

    p_matrix_0_7 = 0.0
    p_home_only_8plus = 0.0
    p_away_only_8plus = 0.0
    p_joint_8plus = 0.0

    for _, _, fh, fa, prob in norm_entries:
        if fh > fa:
            p_home += prob
        elif fh == fa:
            p_draw += prob
        else:
            p_away += prob

        h_8p = fh >= 8
        a_8p = fa >= 8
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
        f"{h}-{a}": round(raw_8x8.get(f"{h}-{a}", 0.0), 6)
        for h in range(8)
        for a in range(8)
    }

    tail_summary = {
        "tail_matrix_0_7": round(p_matrix_0_7, 6),
        "tail_home_8plus": round(p_home_only_8plus, 6),
        "tail_away_8plus": round(p_away_only_8plus, 6),
        "tail_joint_8plus": round(p_joint_8plus, 6),
        "tail_other_overflow": round(p_home_only_8plus + p_away_only_8plus + p_joint_8plus, 6),
        "env_coupling_gamma": round(gamma, 4),
        "negbin_r_h": r_h,
        "negbin_r_a": r_a,
        "openness_score": openness_score,
        "uncertainty_score": uncertainty_score,
    }

    return round(p_home, 4), round(p_draw, 4), round(p_away, 4), full_8x8, tail_summary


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


def parse_clock_info(status_obj: Dict[str, Any], norm_status: str) -> Tuple[int, str]:
    if norm_status == "SCHEDULED":
        return 0, "赛前"
    if norm_status == "PAUSED":
        return 45, "中场休息"
    if norm_status == "FINISHED":
        return 90, "完赛终场"

    period = int(status_obj.get("period") or 1)
    disp = str(status_obj.get("displayClock") or "").strip()
    m = re.match(r"^(\d+)(?:\+(\d+))?", disp)
    if m:
        base_min = int(m.group(1))
        extra_min = int(m.group(2)) if m.group(2) else 0
        label = f"{base_min}+{extra_min}'" if extra_min > 0 else f"{base_min}'"
        return base_min + extra_min, label

    clock_sec = float(status_obj.get("clock") or 0)
    approx_min = max(1, int(clock_sec // 60))
    if period == 2 and approx_min < 45:
        approx_min += 45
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
        type_text = str(ev_type_obj.get("text") or ev_type_obj.get("type") or "").lower()
        raw_text = str(ev.get("text") or ev.get("shortText") or "").strip()
        clock = str((ev.get("clock") or {}).get("displayValue") or "").strip()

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

        ev_id = str(ev.get("id") or f"{clock}_{type_text}_{'_'.join(names)}_{idx}")
        low_raw = raw_text.lower()

        if ev.get("scoringPlay") or "goal" in type_text or "penalty - scored" in type_text:
            scorer = names[0] if len(names) >= 1 else "未知球员"
            assister = names[1] if len(names) >= 2 else ""

            if "own goal" in type_text or "own goal" in low_raw:
                detail = f"⚽ {clock} [{side}] {scorer} 乌龙球"
            elif "penalty" in type_text or "penalty" in low_raw:
                detail = f"⚽ {clock} [{side}] {scorer} 点球破门"
            else:
                assist_str = f"（助攻：{assister}）" if assister else ""
                detail = f"⚽ {clock} [{side}] {scorer} 进球{assist_str}"

            parsed.append({
                "uid": ev_id, "type": "goal", "side_key": side_key,
                "clock": clock, "side": side, "text_cn": detail,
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

        elif ev.get("yellowCard") or "yellow card" in type_text or "yellow card" in low_raw:
            player = names[0] if names else "未知球员"
            detail = f"🟨 {clock} [{side}] {player} 黄牌"
            parsed.append({
                "uid": ev_id, "type": "yellow_card", "side_key": side_key,
                "clock": clock, "side": side, "text_cn": detail,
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


def extract_all_boxscore_stats(summary_data: Dict[str, Any], home_team_id: str) -> Dict[str, Any]:
    stats: Dict[str, Any] = {
        "poss_h": None, "poss_a": None,
        "shots_h": None, "shots_a": None,
        "sot_h": None, "sot_a": None,
        "corners_h": None, "corners_a": None,
        "saves_h": None, "saves_a": None,
        "fouls_h": None, "fouls_a": None,
        "yellow_h": 0, "yellow_a": 0,
        "red_h": 0, "red_a": 0,
        "offsides_h": None, "offsides_a": None,
        "pass_pct_h": None, "pass_pct_a": None,
        "lineup_confirmed": False,
        "home_starters": [],
        "away_starters": [],
        "home_bench": [],
        "away_bench": [],
        "espn_injuries": [],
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

    if starter_count >= 20:
        stats["lineup_confirmed"] = True

    for inj_group in summary_data.get("injuries") or []:
        t_name = ((inj_group.get("team") or {}).get("displayName")) or ""
        for item in inj_group.get("injuries") or []:
            ath_name = ((item.get("athlete") or {}).get("displayName")) or ""
            st_txt = str(item.get("status") or "")
            if ath_name:
                stats["espn_injuries"].append(f"{t_name}: {ath_name} ({st_txt})")

    return stats


def _clean_player_key(name_with_pos: str) -> str:
    return re.sub(r"\([^)]*\)", "", str(name_with_pos or "")).strip().lower()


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
        "summary_text": "暂无上一场首发记录可对比",
    }
    if not team_name:
        return result

    try:
        cur_dt = datetime.fromisoformat(str(current_match_date).replace("Z", "+00:00"))
    except Exception:
        cur_dt = datetime.now(timezone.utc) + timedelta(days=365)

    candidate_matches: List[Tuple[datetime, dict]] = []
    t_low = team_name.strip().lower()

    for mid, m_row in existing_matches.items():
        if mid == current_match_id:
            continue
        h_low = str(m_row.get("home_team") or "").strip().lower()
        a_low = str(m_row.get("away_team") or "").strip().lower()
        if t_low != h_low and t_low != a_low:
            continue

        try:
            m_dt = datetime.fromisoformat(str(m_row.get("match_date") or "").replace("Z", "+00:00"))
        except Exception:
            continue

        if m_dt < cur_dt:
            candidate_matches.append((m_dt, m_row))

    candidate_matches.sort(key=lambda x: x[0], reverse=True)

    for _, prev_m in candidate_matches:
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
            break

    return result


async def _resolve_espn_team_id(
    client: httpx.AsyncClient,
    league_slug: str,
    team_name: str,
) -> str:
    if not team_name or not league_slug or league_slug == "db_fallback":
        return ""
    try:
        url = f"{ESPN_BASE}/{league_slug}/teams?limit=100"
        resp = await client.get(url, timeout=5.0, headers=ESPN_HEADERS)
        if resp.status_code != 200:
            return ""
        target = team_name.strip().lower()
        teams_wrap = (((resp.json().get("sports") or [{}])[0].get("leagues") or [{}])[0].get("teams")) or []
        for item in teams_wrap:
            t = item.get("team") or {}
            disp = str(t.get("displayName") or "").lower()
            short = str(t.get("shortDisplayName") or "").lower()
            if target == disp or target == short or (len(target) >= 4 and (target in disp or disp in target)):
                return str(t.get("id") or "")
    except Exception:
        pass
    return ""


def compute_context_weighted_form_stats(
    completed_matches: List[Dict[str, Any]],
    target_league_slug: str,
    target_is_home: bool,
    target_dt: datetime,
    ratings_map: Optional[Dict[str, Dict[str, Any]]] = None,
    half_life_days: float = 35.0,
) -> Dict[str, Any]:
    """
    去冗余多维同场景战绩加权：
    1. 单一半衰期指数时间衰减（2^(-days_ago / H)），移除冗余的顺序乘数；
    2. 进失球分开调整对手强弱影响（GF 结合对手防守弱度，GA 结合对手进攻强度），
       仅在跨赛事且面对弱队时适度下调有效进球，避免双重惩罚。
    """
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

    for m in completed_matches[:5]:
        gf = float(m["gf"])
        ga = float(m["ga"])
        ev_dt: datetime = m["dt"]
        ev_slug: str = m.get("slug") or ""
        ev_is_home: bool = bool(m.get("is_home"))
        opp_name: str = m.get("opp_name") or ""
        rot_cnt: Optional[int] = m.get("rotated_count")
        has_red: bool = bool(m.get("has_red"))

        comp_w = 1.18 if ev_slug == target_league_slug else 0.88

        opp_rec = (ratings_map or {}).get(opp_name) or {}
        opp_atk = clamp(float(opp_rec.get("attack_strength") or 1.0), 0.70, 1.45)
        opp_def_weak = clamp(float(opp_rec.get("defense_weakness") or 1.0), 0.70, 1.45)
        opp_strength = clamp(0.5 * (opp_atk + opp_def_weak), 0.70, 1.35)
        opp_w = clamp(0.80 + 0.20 * opp_strength, 0.75, 1.15)

        venue_w = 1.08 if (ev_is_home == target_is_home) else 0.92

        days_ago = max(0.0, (target_dt - ev_dt).total_seconds() / 86400.0)
        time_w = math.pow(2.0, -days_ago / h_days)

        rot_w = 0.82 if (rot_cnt is not None and rot_cnt >= 5) else 1.0
        anom_w = 0.65 if has_red else 1.0

        total_w = max(0.05, comp_w * opp_w * venue_w * time_w * rot_w * anom_w)

        cross_weak_opp = (ev_slug != target_league_slug) and (opp_strength < 0.90)
        gf_scale = 0.88 if cross_weak_opp else 1.0
        eff_gf = gf * gf_scale * clamp(1.0 / math.sqrt(opp_def_weak), 0.85, 1.15)
        eff_ga = ga * clamp(1.0 / math.sqrt(opp_atk), 0.85, 1.15)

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
    }


async def fetch_team_recent_form(
    client: httpx.AsyncClient,
    league_slug: str,
    team_id: str,
    team_name: str,
    before_iso: str,
    target_is_home: bool = True,
    ratings_map: Optional[Dict[str, Dict[str, Any]]] = None,
    existing_matches: Optional[Dict[str, dict]] = None,
    existing_snaps: Optional[Dict[str, List[dict]]] = None,
) -> Dict[str, Any]:
    """拉取本国联赛及欧战近5场完赛记录，并结合多维上下文加权"""
    empty_res: Dict[str, Any] = {
        "has_data": False,
        "last_match_str": "暂无官方近期完赛记录",
        "recent_lines": [],
        "avg_gf": None,
        "avg_ga": None,
        "win_rate": None,
    }
    if not league_slug or league_slug == "db_fallback":
        return empty_res

    resolved_id = str(team_id or "").strip()
    if not resolved_id:
        resolved_id = await _resolve_espn_team_id(client, league_slug, team_name)
    if not resolved_id:
        return empty_res

    try:
        cutoff_dt = datetime.fromisoformat(str(before_iso).replace("Z", "+00:00"))
    except Exception:
        cutoff_dt = datetime.now(timezone.utc)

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

    slugs_to_check = list(dict.fromkeys([league_slug, "uefa.champions", "uefa.europa"]))
    seen_ids = set()
    completed: List[Dict[str, Any]] = []

    for slg in slugs_to_check:
        try:
            url = f"{ESPN_BASE}/{slg}/teams/{resolved_id}/schedule"
            resp = await client.get(url, timeout=6.0, headers=ESPN_HEADERS)
            if resp.status_code != 200:
                await asyncio.sleep(0.12)
                continue
            for ev in resp.json().get("events") or []:
                ev_id = str(ev.get("id") or "")
                if not ev_id or ev_id in seen_ids:
                    continue
                seen_ids.add(ev_id)

                comps = ev.get("competitions") or []
                if not comps:
                    continue
                comp = comps[0]
                st_state = str(((comp.get("status") or {}).get("type") or {}).get("state") or "").lower()
                if st_state != "post":
                    continue

                ev_date_str = str(ev.get("date") or comp.get("date") or "")
                try:
                    ev_dt = datetime.fromisoformat(ev_date_str.replace("Z", "+00:00"))
                except Exception:
                    continue
                if ev_dt >= cutoff_dt:
                    continue

                competitors = comp.get("competitors") or []
                if len(competitors) < 2:
                    continue

                my_c = next((c for c in competitors if str((c.get("team") or {}).get("id") or "") == resolved_id), None)
                opp_c = next((c for c in competitors if str((c.get("team") or {}).get("id") or "") != resolved_id), None)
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
                is_home = (my_c.get("homeAway") == "home")
                venue_cn = "主场" if is_home else "客场"
                date_short = ev_dt.strftime("%m-%d")
                lg_label = "欧冠" if slg == "uefa.champions" else ("欧联" if slg == "uefa.europa" else "本线赛事")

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
                    for s in snaps:
                        meta = (s.get("top_scores") or {}).get("_dfis_meta") or {}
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
                    "slug": slg,
                    "is_home": is_home,
                    "opp_name": opp_name,
                    "rotated_count": rot_cnt,
                    "has_red": has_red,
                })
        except Exception:
            pass
        await asyncio.sleep(0.12)

    if not completed:
        return empty_res

    completed.sort(key=lambda x: x["dt"], reverse=True)
    return compute_context_weighted_form_stats(
        completed_matches=completed[:5],
        target_league_slug=league_slug,
        target_is_home=target_is_home,
        target_dt=cutoff_dt,
        ratings_map=ratings_map,
    )


def _strip_html(raw: str) -> str:
    txt = html.unescape(raw or "")
    txt = re.sub(r"<[^>]+>", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


async def fetch_free_prematch_news(
    client: httpx.AsyncClient,
    home_team: str,
    away_team: str,
    league_slug: str = "",
) -> Tuple[str, str]:
    async def get_team_rss(t_name: str) -> List[str]:
        out: List[str] = []
        try:
            query = (
                f'"{t_name}" (injury OR injured OR "ruled out" OR doubtful OR squad OR lineup OR "press conference") '
                f'-transfer -rumor -signing -bid when:3d'
            )
            rss_url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}&hl=en-US&gl=US&ceid=US:en"
            resp = await client.get(
                rss_url,
                timeout=6.0,
                headers={"User-Agent": ESPN_HEADERS["User-Agent"]},
            )
            if resp.status_code == 200 and resp.text:
                root = ET.fromstring(resp.text)
                for item in root.findall(".//item")[:5]:
                    title = (item.findtext("title") or "").strip()
                    pub_date = (item.findtext("pubDate") or "").strip()[:16]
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

    h_merged = list(dict.fromkeys(h_espn + h_rss))[:6]
    a_merged = list(dict.fromkeys(a_espn + a_rss))[:6]

    h_txt = "\n".join(h_merged) if h_merged else f"暂无 {home_team} 额外外部新闻"
    a_txt = "\n".join(a_merged) if a_merged else f"暂无 {away_team} 额外外部新闻"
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
                mods["home_mod"] = round(clamp(float(parsed_mod["home_mod"]), 0.78, 1.22), 3)
            if "away_mod" in parsed_mod:
                mods["away_mod"] = round(clamp(float(parsed_mod["away_mod"]), 0.78, 1.22), 3)
            if "total_goals_mod" in parsed_mod:
                mods["total_goals_mod"] = round(clamp(float(parsed_mod["total_goals_mod"]), 0.85, 1.18), 3)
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
    curr_probs: Tuple[float, float, float],
    home_rot: Optional[Dict[str, Any]] = None,
    away_rot: Optional[Dict[str, Any]] = None,
    cur_mods: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    home_form: Optional[Dict[str, Any]] = None,
    away_form: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str, str, Dict[str, float], str]:
    p_h, p_d, p_a = curr_probs
    new_subs = [e for e in new_events if e["type"] == "sub"]
    cur_h_mod, cur_a_mod, cur_tot_mod = cur_mods

    if prev_snap:
        prev_h = float(prev_snap.get("prob_home") or 0)
        prev_d = float(prev_snap.get("prob_draw") or 0)
        prev_a = float(prev_snap.get("prob_away") or 0)
        dh, dd, da = (p_h - prev_h) * 100, (p_d - prev_d) * 100, (p_a - prev_a) * 100
        prob_context = (
            f"此前判断：{home_team}赢面 {prev_h*100:.1f}%，打平 {prev_d*100:.1f}%，{away_team}赢面 {prev_a*100:.1f}%\n"
            f"当前底盘参考：{home_team}赢面 {p_h*100:.1f}%（变化 {dh:+.1f}%），打平 {p_d*100:.1f}%（变化 {dd:+.1f}%），{away_team}赢面 {p_a*100:.1f}%（变化 {da:+.1f}%）"
        )
    else:
        dh = dd = da = 0.0
        prob_context = f"当前胜算底盘参考：{home_team}赢面 {p_h*100:.1f}%，打平 {p_d*100:.1f}%，{away_team}赢面 {p_a*100:.1f}%"

    def build_fallback(reason_tag: str) -> Tuple[str, str, str, Dict[str, float], str]:
        sub_note = "；".join(s.get("text_cn", "") for s in new_subs) if new_subs else ""
        sot_h, sot_a = box_stats.get("sot_h") or 0, box_stats.get("sot_a") or 0
        poss_h, poss_a = box_stats.get("poss_h") or 50, box_stats.get("poss_a") or 50
        inj_list = box_stats.get("espn_injuries") or []
        inj_note = f"官方伤停名单显示：{'；'.join(inj_list[:6])}。" if inj_list else "目前官方接口暂未列出新增伤停名单。"
        h_last = (home_form or {}).get("last_match_str") or "暂无"
        a_last = (away_form or {}).get("last_match_str") or "暂无"
        fallback_mods: Dict[str, float] = {}

        if mode == "LINEUP":
            hs_str = "、".join(box_stats.get("home_starters") or []) or "官方暂未放出完整首发名单"
            as_str = "、".join(box_stats.get("away_starters") or []) or "官方暂未放出完整首发名单"
            h_rot_n = (home_rot or {}).get("rotated_count")
            a_rot_n = (away_rot or {}).get("rotated_count")
            rot_note = ""
            if h_rot_n is not None and h_rot_n >= 5:
                fallback_mods["home_mod"] = round(clamp(cur_h_mod * 0.92, 0.78, 1.22), 3)
                rot_note += f"{home_team}相比上轮轮换了 {h_rot_n} 名球员，阵容磨合面临考验；"
            if a_rot_n is not None and a_rot_n >= 5:
                fallback_mods["away_mod"] = round(clamp(cur_a_mod * 0.92, 0.78, 1.22), 3)
                rot_note += f"{away_team}相比上轮大幅轮换 {a_rot_n} 人，客场战力有所保留；"

            txt = (
                f"【双方首发与轮换深度前瞻】本场{league_cn}交锋（{home_team} vs {away_team}）：\n"
                f"主队首发：{hs_str}；客队首发：{as_str}。{rot_note}{inj_note}\n"
                f"结合目前纸面配置与主客场因素，{home_team}赢面 {p_h*100:.1f}%，平局可能 {p_d*100:.1f}%，{away_team}赢面 {p_a*100:.1f}%。"
            )
            return txt, f"首发前瞻：{home_team} {p_h*100:.1f}% vs {away_team} {p_a*100:.1f}%", sub_note, fallback_mods, f"FALLBACK:{reason_tag}"

        if mode == "HALFTIME":
            txt = (
                f"【上半场战况综述】半场哨响，{home_team} {home_score}-{away_score} {away_team}。"
                f"前 45 分钟双方控球率 {poss_h}% 比 {poss_a}%，射正 {sot_h} 比 {sot_a}。\n\n"
                f"【下半场走势预测】易边再战后，目前{home_team}赢面 {p_h*100:.1f}%，打平可能 {p_d*100:.1f}%，{away_team}赢面 {p_a*100:.1f}%。"
            )
            return txt, f"半场 {home_score}-{away_score}：主 {p_h*100:.1f}% / 平 {p_d*100:.1f}%", sub_note, {}, f"FALLBACK:{reason_tag}"

        if mode == "FULLTIME":
            ev_list = "；".join(e["text_cn"] for e in all_events) if all_events else "双方鏖战 90 分钟"
            txt = (
                f"【赛后复盘】终场哨响，{home_team}与{away_team}战成 {home_score}-{away_score}。\n\n"
                f"关键节点：{ev_list}。全场控球 {poss_h}%-{poss_a}%，射正 {sot_h}-{sot_a}。"
            )
            return txt, f"终场定格 {home_score}-{away_score}", sub_note, {}, f"FALLBACK:{reason_tag}"

        if mode == "PREMATCH_INTEL":
            txt = (
                f"【近期战绩与赛前动态】{home_team}上一场：{h_last}；{away_team}上一场：{a_last}。{inj_note}"
                f"结合两队近期攻防表现与主客场对比，目前判断{home_team}赢面 {p_h*100:.1f}%，平局 {p_d*100:.1f}%，{away_team}赢面 {p_a*100:.1f}%。"
            )
            return txt, f"赛前校准：主 {p_h*100:.1f}% / 客 {p_a*100:.1f}%", sub_note, {}, f"FALLBACK:{reason_tag}"

        ev_desc = "；".join(e["text_cn"] for e in new_events) if new_events else f"比赛来到 {clock_label}"
        txt = (
            f"{ev_desc}。场上控球 {poss_h}%-{poss_a}%，射正 {sot_h}-{sot_a}，"
            f"{home_team}赢面 {p_h*100:.1f}%（{dh:+.1f}%），平局 {p_d*100:.1f}%（{dd:+.1f}%），{away_team}赢面 {p_a*100:.1f}%（{da:+.1f}%）。"
        )
        return txt, f"{clock_label}：主 {dh:+.1f}% · 平 {dd:+.1f}% · 客 {da:+.1f}%", sub_note, {}, f"FALLBACK:{reason_tag}"

    if not GEMINI_API_KEY:
        return build_fallback("NO_GEMINI_KEY")

    common_ban_rule = (
        "【铁律1：绝对说人话】在 ===LONG===、===SHORT===、===SUB=== 的正文里，严禁出现任何数学或统计建模术语（绝对不准出现“泊松”、“负二项”、“λ”、“lambda”、“期望进球”、“预期进球值”、“Dixon-Coles”、“参数”、“乘数”、“收敛”、“方差”、“概率分布”等词），把概率升降用日常资深球迷聊球的口吻自然展开。\n"
        "【铁律2：严禁张冠李戴】只能依据下方提供的【两队真实近期赛果】与【各自伤停新闻】分析，绝对不准把新闻里提到的对手主帅或转会传闻球员安到本队头上！若某条新闻与本队伤停/备战无关，直接忽略。\n"
        "【铁律3：战绩以官方档案为准】所有历史比赛的胜负与比分必须100%以【两队真实近期战果档案】为准，严禁采信英文新闻标题里的主客场数字顺序（英文标题常把客队赢球写成 '主队 2-4 客队'，切勿看反）！若档案显示“暂无近5场记录”，严禁编造上一场对手和比分。"
    )

    mod_calibration_rule = (
        "【===MOD=== 战力量化刻度标准（必须严格执行）】\n"
        "- 1.00：阵容齐整或仅有边缘替补伤停；\n"
        "- 0.94 ~ 0.97：1名常规主力缺阵或主动轮换 3~4 人；\n"
        "- 0.88 ~ 0.93：核心射手/中场指挥官/主力门将伤缺，或杯赛/周中轮换 5 名以上主力；\n"
        "- 0.80 ~ 0.87：大面积伤病潮（3名以上核心同时缺阵）或派上全替补二队；\n"
        "- 1.03 ~ 1.12：伤愈核心复出、生死战全力尽出、或杯赛强队全主力打低级别/轮换队。\n"
        "- total_goals_mod：杯赛/强弱悬殊对攻局给 1.05~1.15；淘汰赛首回合谨慎防反给 0.90~0.95。"
    )

    events_timeline_str = "\n".join(f"- {e['text_cn']}" for e in all_events) if all_events else "暂无关键事件记录"
    new_events_str = "\n".join(f"- {e['text_cn']}" for e in new_events) if new_events else "无新增进球/红黄牌/换人"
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

    if mode == "LINEUP":
        h_start = "、".join(box_stats.get("home_starters") or []) or "未获取"
        a_start = "、".join(box_stats.get("away_starters") or []) or "未获取"
        h_bench = "、".join(box_stats.get("home_bench") or []) or "未获取"
        a_bench = "、".join(box_stats.get("away_bench") or []) or "未获取"
        inj_str = "；".join(box_stats.get("espn_injuries") or []) or "无官方补充伤停"

        prompt = f"""你是一位资深足球战术解说员。现在 {league_cn} 焦点战 {home_team}（主） vs {away_team}（客） 的首发与替补名单配置需要深度战术拆解，同时你需要根据【赛事性质（联赛/欧战/杯赛）、跨场轮换幅度、伤停缺阵与板凳深度】为两队给出战力修正系数！
{common_ban_rule}
{mod_calibration_rule}

【双方近期战绩、名单与轮换对比】
- {home_team} 近5场真实赛果：
{h_recent_lines}
- {away_team} 近5场真实赛果：
{a_recent_lines}
- {home_team} 本场首发11人：{h_start}
- {home_team} 替补席：{h_bench}
- {home_team} 跨场轮换对比：{h_rot_summary}
- {away_team} 本场首发11人：{a_start}
- {away_team} 替补席：{a_bench}
- {away_team} 跨场轮换对比：{a_rot_summary}
- 已知伤停补充：{inj_str}
- 当前战力系数：主队={cur_h_mod}，客队={cur_a_mod}，总进球倾向={cur_tot_mod}
- {prob_context}

请严格按以下格式输出（写一篇 **600~850 字** 的深度首发战术前瞻）：
===LONG===
【近期状态与主队排兵意图】先交代{home_team}上一场及近期战绩表现，再分析本套首发排出了什么阵型打法、相比上一场的轮换幅度以及前场进攻组合与隐患。
【客队近况与对位博弈】交代{away_team}近期走势，分析客队首发配置与轮换意图，双方在中场绞杀、边路推进与定位球攻防上会如何互相限制。
【板凳奇兵与下半场后手】点名双方替补席上真正能改变战局的球员，60分钟后谁的体能储备和换人空间更有优势，以及这套阵容对比如何决定本场胜算格局。
===SHORT===
写一句30字以内的看点摘要
===SUB===
===MOD===
{{"home_mod": 1.0, "away_mod": 1.0, "total_goals_mod": 1.0}}
"""

    elif mode == "PREMATCH_INTEL":
        inj_str = "；".join(box_stats.get("espn_injuries") or []) or "暂无"
        h_news_str, a_news_str = await fetch_free_prematch_news(
            client=client,
            home_team=home_team,
            away_team=away_team,
            league_slug=box_stats.get("league_slug", ""),
        )
        prompt = f"""你是一位严谨、消息灵通的足球跟队记者与战术评论员。请严格依据下方【两队真实近期赛果】与【各自伤停新闻线索】，深度解读即将开打的 {league_cn} 比赛：{home_team}（主） vs {away_team}（客）（开赛时间：{match_date_str}），并给出量化战力修正！
{common_ban_rule}
{mod_calibration_rule}

【两队真实近期战果档案】
- {home_team}（主队）最近5场真实赛果：
{h_recent_lines}
- {away_team}（客队）最近5场真实赛果：
{a_recent_lines}

【两队各自最新新闻线索】
- {home_team} 相关动态：
{h_news_str}
- {away_team} 相关动态：
{a_news_str}

【其他背景】
- 官方伤病记录：{inj_str}
- {home_team} 上一场首发参考：{h_rot_summary}
- {away_team} 上一场首发参考：{a_rot_summary}
- 当前战力系数：主队={cur_h_mod}，客队={cur_a_mod}，总进球倾向={cur_tot_mod}
- {prob_context}

请按以下格式输出一篇 **550~800 字** 的深度赛前前瞻：
===LONG===
【近况复盘与上一场比赛剖析】结合两队近5场的胜负与得失球走势，分析双方当前的士气、体能间隔与竞技状态。
【伤停动态与阵容轮换线索】结合官方伤停名单与各自新闻线索，客观梳理确认伤缺、出战成疑或复出的球员及赛程影响。
【战术对位与胜负手研判】结合两队近期攻防效率、主客场表现差异与阵容配置，分析胜算格局与比赛节奏。
===SHORT===
写一句30字以内的具体赛前情报摘要
===SUB===
===MOD===
{{"home_mod": 1.0, "away_mod": 1.0, "total_goals_mod": 1.0}}
"""

    elif mode == "HALFTIME":
        h_bench = "、".join(box_stats.get("home_bench") or []) or "未知"
        a_bench = "、".join(box_stats.get("away_bench") or []) or "未知"
        prompt = f"""你是一位顶级足球评论员。现在 {league_cn} 比赛 {home_team}（主） vs {away_team}（客） 需要撰写【中场深度大文章】，当前比分 {home_score}-{away_score}！
{common_ban_rule}

【半场全貌】
- 当前比分：{home_team} {home_score} - {away_score} {away_team}
- 关键事件：
{events_timeline_str}
- 场面技术统计：{stats_str}
- {home_team} 替补席可用后手：{h_bench}
- {away_team} 替补席可用后手：{a_bench}
- {prob_context}

请写一篇 **750~1100 字** 的【中场深度大文章】，严格按以下格式输出：
===LONG===
【上半场深度综述：谁掌握了真正的节奏？】
结合控球、射正、关键事件与攻防转换效率，详细复盘前 45 分钟的比赛进程。

【下半场前瞻与主帅变招预测】
深度分析双方中场可能的战术调整方向、替补席后手人选与下半场胜负走向。
===SHORT===
写一句30字以内的半场总结与下半场看点
===SUB===
"""

    elif mode == "FULLTIME":
        prompt = f"""你是一位资深足球专栏作家。现在为 {league_cn} 焦点战：{home_team} {home_score} - {away_score} {away_team} 撰写【赛后深度复盘大文章】！
{common_ban_rule}

【全场赛况档案】
- 比分：{home_team} {home_score} - {away_score} {away_team}
- 全场完整事件时间线：
{events_timeline_str}
- 全场技术统计：{stats_str}

请写一篇 **800~1150 字** 的【赛后深度复盘大文章】，严格按以下格式输出：
===LONG===
【全场战局脉络与胜负手】
全景回顾比赛转折点、关键节点与最终分出胜负（或握手言和）的核心原因。

【战术博弈与关键人物点评】
结合全场攻防表现、技术统计与主帅临场换人调度，点评关键球员的表现与得失。

【赛果复盘与后续启示】
总结这场赛果对两队积分形势、士气与后续赛程的深远影响。
===SHORT===
写一句30字以内的终场战报标题摘要
===SUB===
"""

    else:
        prompt = f"""你正在现场解说 {league_cn} 比赛：{home_team}（主） vs {away_team}（客），现在进行到 {clock_label}，场上比分 {home_score}-{away_score}。
{common_ban_rule}

【刚刚发生了什么】
- 新增事件：
{new_events_str}
- 场上最新统计：{stats_str}
- 胜算变化：
{prob_context}

请用自然、有临场感的资深解说口吻写一段 **220~350 字** 的即时战况深度解读，严格按以下格式输出：
===LONG===
分两小段展开：第一段还原刚刚场上发生的关键变化与攻防细节；第二段结合全场统计说明为什么两队的赢面和场上气势会这样升降，以及接下来十几分钟的看点。
===SHORT===
写一句28字以内的口语化即时波动原因
===SUB===
{"若新增事件里有换人或伤退，用90~140字大白话对比上下场两名球员的技术特点和这次换人的战术意图；若无换人则留空" if new_subs else ""}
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


def _get_prematch_expected_goals(
    match_row: Dict[str, Any],
    snaps: List[Dict[str, Any]],
) -> Tuple[float, float]:
    prof = get_comp_profile("", str(match_row.get("league") or ""))
    auto_snaps = get_auto_snapshots(snaps)
    pre_snaps = [
        s for s in auto_snaps
        if int(s.get("minute") or 0) == 0
        and any(k in str(s.get("stage_label") or "") for k in ("赛前", "首发"))
    ]
    base_snap = pre_snaps[0] if pre_snaps else (auto_snaps[0] if auto_snaps else None)
    if base_snap:
        meta = get_snap_meta(base_snap)
        lh = float(meta.get("lam_h") or 0)
        la = float(meta.get("lam_a") or 0)
        if lh > 0.1 and la > 0.1:
            return lh, la
    return float(prof["avg_h"]), float(prof["avg_a"])


def _has_red_card_in_snaps(snaps: List[Dict[str, Any]]) -> bool:
    for s in snaps:
        meta = get_snap_meta(s)
        if int(meta.get("red_h") or 0) > 0 or int(meta.get("red_a") or 0) > 0:
            return True
    return False


def _continuous_learning_rate(n_samples: int, lr_max: float = 0.11, lr_min: float = 0.035, half_scale: float = 8.0) -> float:
    """平滑衰减学习率，避免第 5 / 第 15 场出现硬阶跃"""
    n = max(0, int(n_samples))
    return lr_min + (lr_max - lr_min) / (1.0 + n / max(1.0, half_scale))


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
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    赛后在线学习：
    1. 使用连续衰减学习率与标准化残差 z = (Actual - Expected) / sqrt(Var)，避免极端比分与档位跳变；
    2. 按主客队各自样本量独立更新，并将攻防拆分为两项温和调整，降低随机噪声误判为实力跃迁。
    """
    prof = get_comp_profile("", league_cn)
    comp_learn_weight = float(prof.get("learn_w") or 1.0)
    red_card_weight = 0.50 if has_red_card else 1.00
    context_scale = comp_learn_weight * red_card_weight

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

    lr_h = _continuous_learning_rate(h_n) * context_scale
    lr_a = _continuous_learning_rate(a_n) * context_scale

    safe_exp_h = max(0.35, float(exp_h))
    safe_exp_a = max(0.35, float(exp_a))
    disp = max(0.05, float(prof.get("tail_disp") or 0.14))

    var_h = safe_exp_h + disp * (safe_exp_h ** 2)
    var_a = safe_exp_a + disp * (safe_exp_a ** 2)

    z_h = clamp((float(actual_h) - safe_exp_h) / math.sqrt(var_h), -2.5, 2.5)
    z_a = clamp((float(actual_a) - safe_exp_a) / math.sqrt(var_a), -2.5, 2.5)

    # 攻击方承担 0.55 权重，防守方承担 0.45 权重，总和为 1.0 避免双重放大
    new_h_atk = clamp(float(h_rec["attack_strength"]) * (1.0 + 0.55 * lr_h * z_h), 0.55, 1.85)
    new_a_def = clamp(float(a_rec["defense_weakness"]) * (1.0 + 0.45 * lr_a * z_h), 0.55, 1.85)

    new_a_atk = clamp(float(a_rec["attack_strength"]) * (1.0 + 0.55 * lr_a * z_a), 0.55, 1.85)
    new_h_def = clamp(float(h_rec["defense_weakness"]) * (1.0 + 0.45 * lr_h * z_a), 0.55, 1.85)

    now_iso = datetime.now(timezone.utc).isoformat()
    h_rec.update({
        "league": league_cn if prof["kind"] == "LEAGUE" else (h_rec.get("league") or league_cn),
        "attack_strength": round(new_h_atk, 4),
        "defense_weakness": round(new_h_def, 4),
        "matches_learned": h_n + 1,
        "updated_at": now_iso,
    })
    a_rec.update({
        "league": league_cn if prof["kind"] == "LEAGUE" else (a_rec.get("league") or league_cn),
        "attack_strength": round(new_a_atk, 4),
        "defense_weakness": round(new_h_def if False else new_a_def, 4),
        "matches_learned": a_n + 1,
        "updated_at": now_iso,
    })

    ratings_map[home_team] = h_rec
    ratings_map[away_team] = a_rec
    return h_rec, a_rec


async def persist_learned_match(
    client: httpx.AsyncClient,
    match_row: Dict[str, Any],
    snaps: List[Dict[str, Any]],
    ratings_map: Dict[str, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if match_row.get("status") != "FINISHED" or match_row.get("is_learned"):
        return None

    home_team = str(match_row.get("home_team") or "").strip()
    away_team = str(match_row.get("away_team") or "").strip()
    if not home_team or not away_team:
        return None

    exp_h, exp_a = _get_prematch_expected_goals(match_row, snaps)
    act_h = int(match_row.get("home_score") or 0)
    act_a = int(match_row.get("away_score") or 0)
    has_red = _has_red_card_in_snaps(snaps)

    h_rec, a_rec = compute_updated_ratings_pair(
        home_team=home_team,
        away_team=away_team,
        league_cn=str(match_row.get("league") or ""),
        exp_h=exp_h,
        exp_a=exp_a,
        actual_h=act_h,
        actual_a=act_a,
        ratings_map=ratings_map,
        has_red_card=has_red,
    )

    upsert_headers = dict(supa_headers())
    upsert_headers["Prefer"] = "resolution=merge-duplicates,return=representation"

    await asyncio.gather(
        client.post(
            f"{SUPABASE_URL}/rest/v1/team_ratings?on_conflict=team_name",
            headers=upsert_headers,
            json=[h_rec, a_rec],
        ),
        client.patch(
            f"{SUPABASE_URL}/rest/v1/matches_history?match_id=eq.{match_row['match_id']}",
            headers=supa_headers(),
            json={"is_learned": True},
        ),
    )
    match_row["is_learned"] = True

    return {
        "match_id": match_row["match_id"],
        "match": f"{home_team} {act_h}-{act_a} {away_team}",
        "expected": f"{exp_h:.2f}-{exp_a:.2f}",
        "red_card_discounted": has_red,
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
) -> Tuple[float, float]:
    """
    赛前基准速率估计：
    1. 以赛事主客场基准为锚点，移除队名 MD5 随机扰动与胜率差双重放大；
    2. 近期进失球与历史学习攻防强度按样本量平滑融合，杯赛适度向均值回归。
    """
    prof = get_comp_profile(league_slug, league_cn)
    avg_h = float(prof["avg_h"])
    avg_a = float(prof["avg_a"])
    is_cup = prof["kind"] == "CUP"

    lam_h = avg_h
    lam_a = avg_a

    hf = home_form or {}
    af = away_form or {}
    if hf.get("has_data") and af.get("has_data"):
        h_gf = float(hf["avg_gf"])
        h_ga = float(hf["avg_ga"])
        a_gf = float(af["avg_gf"])
        a_ga = float(af["avg_ga"])

        if is_cup:
            league_mean_gf = 0.5 * (avg_h + avg_a)
            h_gf = 0.85 * h_gf + 0.15 * league_mean_gf
            a_gf = 0.85 * a_gf + 0.15 * league_mean_gf
            h_ga = 0.85 * h_ga + 0.15 * league_mean_gf
            a_ga = 0.85 * a_ga + 0.15 * league_mean_gf

        # 相对联赛基准的攻防比（围绕 1.0）
        h_atk_rel = clamp(h_gf / max(0.5, avg_h), 0.65, 1.50)
        a_def_rel = clamp(a_ga / max(0.5, avg_a), 0.65, 1.50)
        a_atk_rel = clamp(a_gf / max(0.5, avg_a), 0.65, 1.50)
        h_def_rel = clamp(h_ga / max(0.5, avg_h), 0.65, 1.50)

        form_lam_h = avg_h * math.sqrt(h_atk_rel * a_def_rel)
        form_lam_a = avg_a * math.sqrt(a_atk_rel * h_def_rel)

        w_form = 0.45 if is_cup else 0.55
        lam_h = (1.0 - w_form) * avg_h + w_form * form_lam_h
        lam_a = (1.0 - w_form) * avg_a + w_form * form_lam_a

    if ratings_map and home_team in ratings_map and away_team in ratings_map:
        hr = ratings_map[home_team]
        ar = ratings_map[away_team]
        h_n = int(hr.get("matches_learned") or 0)
        a_n = int(ar.get("matches_learned") or 0)
        if h_n > 0 and a_n > 0:
            h_atk = clamp(float(hr.get("attack_strength") or 1.0), 0.60, 1.75)
            h_def = clamp(float(hr.get("defense_weakness") or 1.0), 0.60, 1.75)
            a_atk = clamp(float(ar.get("attack_strength") or 1.0), 0.60, 1.75)
            a_def = clamp(float(ar.get("defense_weakness") or 1.0), 0.60, 1.75)

            learned_h = avg_h * h_atk * a_def
            learned_a = avg_a * a_atk * h_def
            max_w = 0.55 if is_cup else 0.65
            w_learn = min(max_w, (min(h_n, a_n) / 10.0) * max_w)
            lam_h = (1.0 - w_learn) * lam_h + w_learn * learned_h
            lam_a = (1.0 - w_learn) * lam_a + w_learn * learned_a

    return round(clamp(lam_h, 0.38, 4.20), 3), round(clamp(lam_a, 0.30, 3.80), 3)


def _compute_dynamic_control_factors(
    minute: int,
    hs: int,
    as_: int,
    stats: Dict[str, Any],
    cum_sub_mod_h: float,
    cum_sub_mod_a: float,
) -> Tuple[float, float]:
    """
    动态控场与追击系数 M_control = f(t, delta_G, Possession, Shots, Substitutions)
    """
    ctrl_h = 1.0
    ctrl_a = 1.0

    poss_h = float(stats.get("poss_h") if stats.get("poss_h") is not None else 50.0)
    poss_a = float(stats.get("poss_a") if stats.get("poss_a") is not None else 50.0)
    shots_h = float(stats.get("shots_h") or 0)
    shots_a = float(stats.get("shots_a") or 0)
    sot_h = float(stats.get("sot_h") or 0)
    sot_a = float(stats.get("sot_a") or 0)

    late_prog = clamp((float(minute) - 60.0) / 30.0, 0.0, 1.0)
    gap = hs - as_

    if minute >= 60:
        if gap >= 2:
            opp_pressure = clamp((shots_a - shots_h) * 0.015 + (sot_a - sot_h) * 0.03, -0.10, 0.18)
            poss_stability = clamp((poss_h - 50.0) / 100.0, -0.15, 0.20)
            sub_drag_h = clamp((cum_sub_mod_h - 1.0) * 0.5, -0.10, 0.08)

            base_slowdown = 0.14 * late_prog + 0.06 * max(0.0, poss_stability)
            counter_offset = max(0.0, opp_pressure) * 0.65
            ctrl_h = clamp(1.0 - base_slowdown + counter_offset + sub_drag_h, 0.74, 1.06)

            if opp_pressure > 0.04:
                ctrl_a = clamp(1.0 + 0.06 * late_prog + 0.25 * opp_pressure, 0.95, 1.14)

        elif gap <= -2:
            opp_pressure = clamp((shots_h - shots_a) * 0.015 + (sot_h - sot_a) * 0.03, -0.10, 0.18)
            poss_stability = clamp((poss_a - 50.0) / 100.0, -0.15, 0.20)
            sub_drag_a = clamp((cum_sub_mod_a - 1.0) * 0.5, -0.10, 0.08)

            base_slowdown = 0.14 * late_prog + 0.06 * max(0.0, poss_stability)
            counter_offset = max(0.0, opp_pressure) * 0.65
            ctrl_a = clamp(1.0 - base_slowdown + counter_offset + sub_drag_a, 0.74, 1.06)

            if opp_pressure > 0.04:
                ctrl_h = clamp(1.0 + 0.06 * late_prog + 0.25 * opp_pressure, 0.95, 1.14)

        elif gap == -1:
            attack_push = clamp(
                0.07 + 0.05 * late_prog + max(0.0, (shots_h - shots_a) * 0.012) + max(0.0, (poss_h - 50.0) * 0.002),
                0.04,
                0.22,
            )
            ctrl_h = clamp(1.0 + attack_push, 1.04, 1.24)
            ctrl_a = clamp(1.0 + 0.03 * late_prog, 1.0, 1.08)

        elif gap == 1:
            attack_push = clamp(
                0.07 + 0.05 * late_prog + max(0.0, (shots_a - shots_h) * 0.012) + max(0.0, (poss_a - 50.0) * 0.002),
                0.04,
                0.22,
            )
            ctrl_a = clamp(1.0 + attack_push, 1.04, 1.24)
            ctrl_h = clamp(1.0 + 0.03 * late_prog, 1.0, 1.08)

    return round(ctrl_h, 3), round(ctrl_a, 3)


def compute_full_live_bayesian_lambdas(
    base_lam_h: float,
    base_lam_a: float,
    minute: int,
    hs: int,
    as_: int,
    stats: Dict[str, Any],
    cum_sub_mod_h: float,
    cum_sub_mod_a: float,
) -> Tuple[float, float, Dict[str, Any]]:
    """
    滚球剩余期望进球更新：
    1. 剩余时间比例纳入常规时间与补时/尾声平滑过渡；
    2. 累计射门/角球/越位与控球按已踢时间归一化，避免开局小样本或补时末段过度放大；
    3. 修正门将扑救方向偏差：高扑救数代表承受较大射门压力，不再直接作为防守强弱分母除数。
    """
    eff_min = max(0, min(95, int(minute)))
    if eff_min <= 90:
        rem_frac = max(0.03, (90.0 - eff_min) / 90.0)
    else:
        rem_frac = max(0.01, (95.0 - eff_min) / 90.0)

    # 已踢时间缩放因子：早期缩放更保守，中后段逐步趋近 1.0
    time_scale = clamp(eff_min / 45.0, 0.25, 1.15)

    sot_h = float(stats.get("sot_h") or 0)
    sot_a = float(stats.get("sot_a") or 0)
    shots_h = float(stats.get("shots_h") or 0)
    shots_a = float(stats.get("shots_a") or 0)

    sot_diff_rate = (sot_h - sot_a) * time_scale
    non_sot_diff_rate = ((shots_h - sot_h) - (shots_a - sot_a)) * time_scale

    sot_mod_h = clamp(1.0 + 0.020 * sot_diff_rate + 0.004 * non_sot_diff_rate, 0.82, 1.24)
    sot_mod_a = clamp(1.0 - 0.020 * sot_diff_rate - 0.004 * non_sot_diff_rate, 0.82, 1.24)

    poss_h = float(stats.get("poss_h") if stats.get("poss_h") is not None else 50.0)
    poss_a = float(stats.get("poss_a") if stats.get("poss_a") is not None else 50.0)
    poss_diff = (poss_h - poss_a) / 100.0

    cor_h = float(stats.get("corners_h") or 0)
    cor_a = float(stats.get("corners_a") or 0)
    off_h = float(stats.get("offsides_h") or 0)
    off_a = float(stats.get("offsides_a") or 0)

    set_piece_rate = ((cor_h - cor_a) * 0.010 + (off_h - off_a) * 0.005) * time_scale
    atk_mod_h = clamp(1.0 + 0.12 * poss_diff + set_piece_rate, 0.86, 1.20)
    atk_mod_a = clamp(1.0 - 0.12 * poss_diff - set_piece_rate, 0.86, 1.20)

    # 扑救数反映对手射门压力（轻度温和修正），不再直接除掉对方预期进球
    sv_h = float(stats.get("saves_h") or 0)
    sv_a = float(stats.get("saves_a") or 0)
    pressure_mod_h = clamp(1.0 + 0.004 * (sv_a - sv_h) * time_scale, 0.94, 1.06)
    pressure_mod_a = clamp(1.0 - 0.004 * (sv_a - sv_h) * time_scale, 0.94, 1.06)

    yel_h = float(stats.get("yellow_h") or 0)
    yel_a = float(stats.get("yellow_a") or 0)
    fl_h = float(stats.get("fouls_h") or 0)
    fl_a = float(stats.get("fouls_a") or 0)
    disc_gain_h = clamp(1.0 + 0.005 * yel_a * time_scale + 0.001 * max(0.0, fl_a - fl_h) * time_scale, 0.96, 1.06)
    disc_gain_a = clamp(1.0 + 0.005 * yel_h * time_scale + 0.001 * max(0.0, fl_h - fl_a) * time_scale, 0.96, 1.06)

    red_h = int(stats.get("red_h") or 0)
    red_a = int(stats.get("red_a") or 0)
    # 比赛越早出现红牌，剩余时间内人数差对体能与攻防的累积影响越大
    red_time_factor = clamp(0.65 + 0.45 * rem_frac, 0.65, 1.10)
    red_mod_h = clamp(((0.76 ** red_h) ** red_time_factor) * ((1.16 ** red_a) ** red_time_factor), 0.45, 1.45)
    red_mod_a = clamp(((0.76 ** red_a) ** red_time_factor) * ((1.16 ** red_h) ** red_time_factor), 0.45, 1.45)

    ctrl_mod_h, ctrl_mod_a = _compute_dynamic_control_factors(
        minute=min(90, eff_min),
        hs=hs,
        as_=as_,
        stats=stats,
        cum_sub_mod_h=cum_sub_mod_h,
        cum_sub_mod_a=cum_sub_mod_a,
    )

    dyn_mod_h = red_mod_h * ctrl_mod_h
    dyn_mod_a = red_mod_a * ctrl_mod_a

    lam_h_rem = round(
        max(0.01, base_lam_h * rem_frac * sot_mod_h * atk_mod_h * disc_gain_h * cum_sub_mod_h * dyn_mod_h * pressure_mod_h),
        3,
    )
    lam_a_rem = round(
        max(0.01, base_lam_a * rem_frac * sot_mod_a * atk_mod_a * disc_gain_a * cum_sub_mod_a * dyn_mod_a * pressure_mod_a),
        3,
    )

    meta_extra = {
        "rem_frac": round(rem_frac, 4),
        "dyn_mod_h": round(dyn_mod_h, 3),
        "dyn_mod_a": round(dyn_mod_a, 3),
        "ctrl_mod_h": ctrl_mod_h,
        "ctrl_mod_a": ctrl_mod_a,
        "bench_mod_h": round(cum_sub_mod_h, 3),
        "bench_mod_a": round(cum_sub_mod_a, 3),
        "sot_mod_h": round(sot_mod_h, 3),
        "sot_mod_a": round(sot_mod_a, 3),
        "atk_mod_h": round(atk_mod_h, 3),
        "atk_mod_a": round(atk_mod_a, 3),
        "pressure_mod_h": round(pressure_mod_h, 3),
        "pressure_mod_a": round(pressure_mod_a, 3),
        "disc_gain_h": round(disc_gain_h, 3),
        "disc_gain_a": round(disc_gain_a, 3),
    }
    return lam_h_rem, lam_a_rem, meta_extra


async def fetch_existing_data(
    client: httpx.AsyncClient,
) -> Tuple[Dict[str, dict], Dict[str, List[dict]], Dict[str, dict]]:
    m_res, s_res, r_res = await asyncio.gather(
        client.get(
            f"{SUPABASE_URL}/rest/v1/matches_history?select=*&order=match_date.desc&limit=300",
            headers=supa_headers(),
        ),
        client.get(
            f"{SUPABASE_URL}/rest/v1/prediction_snapshots?select=*&order=created_at.asc&limit=3000",
            headers=supa_headers(),
        ),
        client.get(
            f"{SUPABASE_URL}/rest/v1/team_ratings?select=*&limit=1000",
            headers=supa_headers(),
        ),
    )
    matches_map: Dict[str, dict] = {}
    if m_res.status_code == 200:
        for row in m_res.json():
            matches_map[row["match_id"]] = row

    snaps_map: Dict[str, List[dict]] = {}
    if s_res.status_code == 200:
        for row in s_res.json():
            snaps_map.setdefault(row["match_id"], []).append(row)

    ratings_map: Dict[str, dict] = {}
    if r_res.status_code == 200:
        for row in r_res.json():
            ratings_map[row["team_name"]] = row

    return matches_map, snaps_map, ratings_map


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
) -> Optional[Dict[str, Any]]:
    raw_id = str(ev.get("id") or "")
    match_id = target_db_match_id or (raw_id if raw_id.startswith("espn_") else f"espn_{raw_id}")
    clean_espn_id = raw_id.replace("espn_", "").strip()

    comps = ev.get("competitions") or []
    if not comps:
        return None
    comp = comps[0]
    competitors = comp.get("competitors") or []
    if len(competitors) < 2:
        return None

    home_comp = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
    away_comp = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])

    home_team = (home_comp.get("team") or {}).get("displayName") or "主队"
    away_team = (away_comp.get("team") or {}).get("displayName") or "客队"
    home_team_id = str((home_comp.get("team") or {}).get("id") or "")
    away_team_id = str((away_comp.get("team") or {}).get("id") or "")

    try:
        home_score = int(home_comp.get("score") or 0)
        away_score = int(away_comp.get("score") or 0)
    except ValueError:
        home_score, away_score = 0, 0

    status_obj = comp.get("status") or ev.get("status") or {}
    state_raw = str(((status_obj.get("type") or {}).get("state")) or "pre").lower()
    detail_raw = str(((status_obj.get("type") or {}).get("name")) or "").upper()

    if state_raw == "post" or "FINAL" in detail_raw:
        norm_status = "FINISHED"
    elif state_raw == "in":
        norm_status = "PAUSED" if "HALFTIME" in detail_raw else "IN_PLAY"
    else:
        norm_status = "SCHEDULED"

    match_date = ev.get("date") or comp.get("date") or now_utc.isoformat()
    prev_match = existing_matches.get(match_id)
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
            "home_team": home_team,
            "away_team": away_team,
            "match_date": match_date,
            "status": norm_status,
            "home_score": home_score,
            "away_score": away_score,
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

    need_summary = False
    trigger_reason = ""
    narrative_mode = "LIVE_TICK"

    if is_manual_force:
        need_summary = True
    else:
        if norm_status == "SCHEDULED":
            if not last_auto_snap:
                need_summary = True
                trigger_reason = "赛前初盘前瞻"
                narrative_mode = "PREMATCH_INTEL"
            else:
                last_ts_str = last_auto_snap.get("created_at")
                try:
                    last_dt = datetime.fromisoformat(str(last_ts_str).replace("Z", "+00:00"))
                    hours_elapsed = (now_utc - last_dt).total_seconds() / 3600.0
                except Exception:
                    hours_elapsed = 99.0

                try:
                    ko_dt = datetime.fromisoformat(str(match_date).replace("Z", "+00:00"))
                    mins_to_ko = (ko_dt - now_utc).total_seconds() / 60.0
                except Exception:
                    mins_to_ko = 999.0

                if (0 <= mins_to_ko <= 95 and not last_auto_meta.get("lineup_confirmed")) or hours_elapsed >= 6.0:
                    need_summary = True
                    trigger_reason = "赛前情报/首发核查"
                    narrative_mode = "PREMATCH_INTEL"

        elif norm_status in ("IN_PLAY", "PAUSED"):
            need_summary = True

        elif norm_status == "FINISHED":
            if prev_match.get("status") != "FINISHED" or not any(
                "完赛" in str(s.get("stage_label") or "") for s in auto_snaps
            ):
                need_summary = True
                trigger_reason = "完赛终盘大文章复盘"
                narrative_mode = "FULLTIME"

    if not need_summary:
        if (
            not is_manual_force
            and norm_status == "FINISHED"
            and ratings_map is not None
            and prev_match
            and not prev_match.get("is_learned")
        ):
            prev_match["status"] = "FINISHED"
            prev_match["home_score"] = home_score
            prev_match["away_score"] = away_score
            await persist_learned_match(client, prev_match, match_snaps, ratings_map)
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
            target_is_home=True, ratings_map=ratings_map,
            existing_matches=existing_matches, existing_snaps=existing_snaps,
        ),
        fetch_team_recent_form(
            client, league_slug, away_team_id, away_team, match_date,
            target_is_home=False, ratings_map=ratings_map,
            existing_matches=existing_matches, existing_snaps=existing_snaps,
        ),
    )

    comp_prof = get_comp_profile(league_slug, league_cn)
    base_disp = float(comp_prof["tail_disp"])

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
    )

    box_stats = extract_all_boxscore_stats(summary_data, home_team_id)
    box_stats["league_slug"] = league_slug
    all_events = extract_concrete_events(summary_data, home_team_id, home_team, away_team)
    prev_seen_uids = set(prev_meta.get("seen_event_uids") or [])
    new_events = [e for e in all_events if e["uid"] not in prev_seen_uids]
    current_seen_uids = [e["uid"] for e in all_events]

    minute_val, clock_label = parse_clock_info(status_obj, norm_status)

    if is_manual_force:
        clean_mode = (override_mode or "AUTO").strip().upper()
        if clean_mode in ("PREMATCH_INTEL", "LINEUP", "HALFTIME", "FULLTIME", "LIVE_TICK"):
            narrative_mode = clean_mode
        else:
            if norm_status == "FINISHED":
                narrative_mode = "FULLTIME"
            elif norm_status == "PAUSED":
                narrative_mode = "HALFTIME"
            elif norm_status == "IN_PLAY":
                narrative_mode = "LIVE_TICK"
            else:
                narrative_mode = "LINEUP" if box_stats["lineup_confirmed"] else "PREMATCH_INTEL"

        mode_titles = {
            "PREMATCH_INTEL": "强制刷新·赛前情报与伤停校准",
            "LINEUP": "强制刷新·首发与替补深度解析",
            "HALFTIME": "强制刷新·中场综述与下半场预测",
            "FULLTIME": "强制刷新·赛后大文章复盘",
            "LIVE_TICK": f"强制刷新·即时战况解读 ({clock_label})",
        }
        trigger_reason = mode_titles.get(narrative_mode, "强制刷新战况分析")
    else:
        if norm_status == "SCHEDULED":
            if box_stats["lineup_confirmed"] and not last_auto_meta.get("lineup_confirmed"):
                trigger_reason = "官方首发与替补深度解析"
                narrative_mode = "LINEUP"
            elif trigger_reason == "赛前情报/首发核查":
                last_ts_str = last_auto_snap.get("created_at") if last_auto_snap else None
                if last_ts_str:
                    try:
                        last_dt = datetime.fromisoformat(str(last_ts_str).replace("Z", "+00:00"))
                        if (now_utc - last_dt).total_seconds() < 6 * 3600:
                            return None
                    except Exception:
                        pass
                trigger_reason = "赛前6小时伤停与发布会动态"
                narrative_mode = "PREMATCH_INTEL"

        elif norm_status in ("IN_PLAY", "PAUSED"):
            prev_score_pair = (int(prev_match.get("home_score") or 0), int(prev_match.get("away_score") or 0))
            curr_score_pair = (home_score, away_score)
            score_changed = curr_score_pair != prev_score_pair
            status_changed = prev_match.get("status") != norm_status

            last_min = int(last_auto_snap.get("minute") or 0) if last_auto_snap else -1
            bucket_changed = (minute_val // 15) != (last_min // 15)
            late_game_tick = (minute_val >= 75 and minute_val != last_min)

            if norm_status == "PAUSED" and (
                status_changed or not any("中场" in str(s.get("stage_label") or "") for s in auto_snaps)
            ):
                trigger_reason = "中场综述与下半场预测"
                narrative_mode = "HALFTIME"
            elif new_events:
                types_present = {e["type"] for e in new_events}
                has_injury = any(e.get("is_injury") for e in new_events)
                if "goal" in types_present:
                    trigger_reason = "进球战况更新"
                elif "red_card" in types_present:
                    trigger_reason = "红牌减员战况更新"
                elif has_injury:
                    trigger_reason = "伤退换人战况更新"
                elif "sub" in types_present:
                    trigger_reason = "换人调整战况更新"
                elif "yellow_card" in types_present:
                    trigger_reason = "黄牌警告战况更新"
                else:
                    trigger_reason = "关键事件战况更新"
                narrative_mode = "LIVE_TICK"
            elif score_changed:
                trigger_reason = "比分变化战况更新"
                narrative_mode = "LIVE_TICK"
            elif status_changed and norm_status == "IN_PLAY":
                trigger_reason = "下半场开球节点"
                narrative_mode = "LIVE_TICK"
            elif late_game_tick:
                trigger_reason = f"尾声阶段战况 ({clock_label})"
                narrative_mode = "LIVE_TICK"
            elif bucket_changed:
                trigger_reason = f"阶段战况观察 ({clock_label})"
                narrative_mode = "LIVE_TICK"
            else:
                return None

    home_rot = compute_team_lineup_rotation(
        team_name=home_team,
        current_starters=box_stats["home_starters"],
        current_match_id=match_id,
        current_match_date=match_date,
        existing_matches=existing_matches,
        existing_snaps=existing_snaps,
    )
    away_rot = compute_team_lineup_rotation(
        team_name=away_team,
        current_starters=box_stats["away_starters"],
        current_match_id=match_id,
        current_match_date=match_date,
        existing_matches=existing_matches,
        existing_snaps=existing_snaps,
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
    )

    prev_sub_h = float(prev_meta.get("bench_mod_h") or 1.0)
    prev_sub_a = float(prev_meta.get("bench_mod_a") or 1.0)
    new_subs = [e for e in new_events if e["type"] == "sub"]
    cum_sub_h, cum_sub_a = await evaluate_substitutions_mod_with_ai(
        client=client,
        league_cn=league_cn,
        home_team=home_team,
        away_team=away_team,
        clock_label=clock_label,
        home_score=home_score,
        away_score=away_score,
        new_subs=new_subs,
        prev_sub_mod_h=prev_sub_h,
        prev_sub_mod_a=prev_sub_a,
    )

    h_mod = float(prev_match.get("ai_home_mod") or 1.0)
    a_mod = float(prev_match.get("ai_away_mod") or 1.0)
    tot_mod = float(prev_match.get("total_goals_mod") or 1.0)

    def calc_snapshot_probs(cur_h_mod: float, cur_a_mod: float, cur_tot_mod: float):
        adj_h = round(base_h * cur_h_mod * cur_tot_mod, 3)
        adj_a = round(base_a * cur_a_mod * cur_tot_mod, 3)

        if norm_status == "SCHEDULED":
            ph, pd, pa, mat, tail = compute_outcome_and_matrix(
                adj_h, adj_a, 0, 0,
                use_dc=True, base_disp=base_disp,
                openness_score=openness_score, uncertainty_score=uncertainty_score,
                is_live=False,
            )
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
            lh_rem, la_rem, extra = compute_full_live_bayesian_lambdas(
                base_lam_h=adj_h,
                base_lam_a=adj_a,
                minute=minute_val,
                hs=home_score,
                as_=away_score,
                stats=box_stats,
                cum_sub_mod_h=cum_sub_h,
                cum_sub_mod_a=cum_sub_a,
            )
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
        curr_probs=(p_h, p_d, p_a),
        home_rot=home_rot,
        away_rot=away_rot,
        cur_mods=(h_mod, a_mod, tot_mod),
        home_form=home_form,
        away_form=away_form,
    )

    mods_updated = False
    if ai_mods and narrative_mode in ("PREMATCH_INTEL", "LINEUP"):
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
        event_desc = "官方首发与替补阵容已公布" if narrative_mode == "LINEUP" else "赛前伤停与近期战绩校准"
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

    meta_payload: Dict[str, Any] = {
        "is_manual_force": bool(is_manual_force),
        "ai_status": ai_status,
        "clock_label": clock_label,
        "narrative_mode": narrative_mode,
        "comp_kind": comp_prof["kind"],
        "lam_h": lam_h,
        "lam_a": lam_a,
        "lam_total": round(lam_h + lam_a, 3),
        "ai_home_mod": h_mod,
        "ai_away_mod": a_mod,
        "total_goals_mod": tot_mod,
        "lineup_confirmed": box_stats["lineup_confirmed"],
        "home_starters": box_stats["home_starters"],
        "away_starters": box_stats["away_starters"],
        "home_bench": box_stats["home_bench"],
        "away_bench": box_stats["away_bench"],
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

    patch_body: Dict[str, Any] = {
        "status": norm_status,
        "home_score": home_score,
        "away_score": away_score,
        "ai_home_mod": h_mod,
        "ai_away_mod": a_mod,
        "total_goals_mod": tot_mod,
    }
    if narrative_mode in ("LINEUP", "HALFTIME", "FULLTIME") or not prev_match.get("ai_summary") or is_manual_force:
        patch_body["ai_summary"] = ai_analysis_text

    await asyncio.gather(
        client.post(
            f"{SUPABASE_URL}/rest/v1/prediction_snapshots",
            headers=supa_headers(),
            json=snap_row,
        ),
        client.patch(
            f"{SUPABASE_URL}/rest/v1/matches_history?match_id=eq.{match_id}",
            headers=supa_headers(),
            json=patch_body,
        ),
    )

    learned_summary = None
    if norm_status == "FINISHED" and ratings_map is not None:
        prev_match["status"] = "FINISHED"
        prev_match["home_score"] = home_score
        prev_match["away_score"] = away_score
        all_match_snaps = list(match_snaps) + [snap_row]
        learned_summary = await persist_learned_match(client, prev_match, all_match_snaps, ratings_map)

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
        "over_2_5": xg_ou_payload["over_under"]["over_2_5"],
        "btts_yes": xg_ou_payload["btts"]["yes"],
        "openness_score": openness_score,
        "uncertainty_score": uncertainty_score,
        "tail_home_8plus": live_extra.get("tail_home_8plus"),
        "tail_away_8plus": live_extra.get("tail_away_8plus"),
        "home_rotation": home_rot["rotated_count"],
        "away_rotation": away_rot["rotated_count"],
        "home_last_match": home_form.get("last_match_str"),
        "away_last_match": away_form.get("last_match_str"),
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
        "service": "DFIS Narrative Engine V3.6.0-audit-rev (NegBin + Bivariate Env + Dynamic Control)",
        "ai_enabled": bool(GEMINI_API_KEY),
        "primary_model": GEMINI_PRIMARY_MODEL,
        "time": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/learn-bootstrap")
@app.post("/learn-bootstrap")
async def learn_bootstrap():
    if not SUPABASE_URL or not SUPABASE_KEY:
        return {"status": "error", "error": "Missing SUPABASE_URL or SUPABASE_SERVICE_KEY"}

    async with httpx.AsyncClient(timeout=90.0) as client:
        existing_matches, existing_snaps, ratings_map = await fetch_existing_data(client)

        unlearned_finished = sorted(
            [
                m for m in existing_matches.values()
                if m.get("status") == "FINISHED" and not m.get("is_learned")
            ],
            key=lambda x: str(x.get("match_date") or ""),
        )

        learned_logs: List[Dict[str, Any]] = []
        for m_row in unlearned_finished:
            snaps = existing_snaps.get(m_row["match_id"]) or []
            res = await persist_learned_match(client, m_row, snaps, ratings_map)
            if res:
                learned_logs.append(res)

    return {
        "status": "ok",
        "newly_learned_count": len(learned_logs),
        "total_teams_in_ratings": len(ratings_map),
        "details": learned_logs,
    }


@app.get("/force-match/{match_id}")
@app.post("/force-match/{match_id}")
async def force_match_update(
    match_id: str,
    mode: Optional[str] = Query(default="AUTO", description="AUTO / PREMATCH_INTEL / LINEUP / HALFTIME / FULLTIME / LIVE_TICK"),
):
    now_utc = datetime.now(timezone.utc)
    if not SUPABASE_URL or not SUPABASE_KEY:
        return {"status": "error", "error": "Missing SUPABASE_URL or SUPABASE_SERVICE_KEY"}

    clean_req_id = match_id.strip()
    raw_target_id = clean_req_id.replace("espn_", "").strip()

    async with httpx.AsyncClient(timeout=90.0) as client:
        existing_matches, existing_snaps, ratings_map = await fetch_existing_data(client)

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
                f"{SUPABASE_URL}/rest/v1/prediction_snapshots?match_id=eq.{actual_db_match_id}&order=created_at.asc&limit=500",
                headers=supa_headers(),
            )
            if snap_res.status_code == 200:
                existing_snaps[actual_db_match_id] = snap_res.json()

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

            probe_results = await asyncio.gather(
                *[probe_summary(slug, cn) for slug, cn in ordered_leagues]
            )
            hit = next((r for r in probe_results if r is not None), None)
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
                m_dt = datetime.fromisoformat(str(db_row["match_date"]).replace("Z", "+00:00"))
                single_days = [(m_dt + timedelta(days=d)).strftime("%Y%m%d") for d in (0, -1, 1)]
                for league_slug, league_cn in ordered_leagues[:7]:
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


@app.get("/tick")
@app.post("/tick")
async def run_tick():
    now_utc = datetime.now(timezone.utc)
    if not SUPABASE_URL or not SUPABASE_KEY:
        return {
            "status": "error",
            "time": now_utc.isoformat(),
            "matches_scanned": 0,
            "triggered_count": 0,
            "events": [],
            "errors": ["Missing SUPABASE_URL or SUPABASE_SERVICE_KEY"],
        }

    day_tokens = [
        (now_utc + timedelta(days=offset)).strftime("%Y%m%d")
        for offset in (0, 1, 2)
    ]

    scanned_count = 0
    triggered_events: List[Dict[str, Any]] = []
    errors: List[str] = []

    async with httpx.AsyncClient(timeout=90.0) as client:
        existing_matches, existing_snaps, ratings_map = await fetch_existing_data(client)

        sem = asyncio.Semaphore(4)

        async def fetch_league_events(league_slug: str, league_cn: str):
            async with sem:
                events_by_id: Dict[str, Dict[str, Any]] = {}
                league_ok = False
                last_err = ""

                for day_str in day_tokens:
                    try:
                        sb_url = f"{ESPN_BASE}/{league_slug}/scoreboard?dates={day_str}"
                        resp = await client.get(sb_url, timeout=8.0, headers=ESPN_HEADERS)
                        if resp.status_code == 200:
                            league_ok = True
                            for ev in resp.json().get("events") or []:
                                ev_id = str(ev.get("id") or "")
                                if ev_id:
                                    events_by_id[ev_id] = ev
                        else:
                            last_err = f"{league_slug} scoreboard({day_str}) HTTP {resp.status_code}"
                    except Exception as exc:
                        last_err = f"{league_slug} scoreboard({day_str}) err: {exc}"

                    await asyncio.sleep(0.12)

                if not league_ok:
                    try:
                        resp = await client.get(
                            f"{ESPN_BASE}/{league_slug}/scoreboard",
                            timeout=8.0,
                            headers=ESPN_HEADERS,
                        )
                        if resp.status_code == 200:
                            league_ok = True
                            for ev in resp.json().get("events") or []:
                                ev_id = str(ev.get("id") or "")
                                if ev_id:
                                    events_by_id[ev_id] = ev
                        else:
                            last_err = f"{league_slug} scoreboard HTTP {resp.status_code}"
                    except Exception as exc:
                        last_err = f"{league_slug} scoreboard err: {exc}"

                return league_slug, league_cn, league_ok, events_by_id, last_err

        league_results = await asyncio.gather(
            *[fetch_league_events(slug, cn) for slug, cn in LEAGUES]
        )

        for league_slug, league_cn, league_ok, events_by_id, last_err in league_results:
            if not league_ok:
                errors.append(last_err or f"{league_slug} scoreboard failed")
                continue

            for ev in events_by_id.values():
                scanned_count += 1
                try:
                    triggered = await execute_single_match_update(
                        client=client,
                        now_utc=now_utc,
                        league_slug=league_slug,
                        league_cn=league_cn,
                        ev=ev,
                        existing_matches=existing_matches,
                        existing_snaps=existing_snaps,
                        is_manual_force=False,
                        override_mode=None,
                        ratings_map=ratings_map,
                    )
                    if triggered:
                        triggered_events.append(triggered)
                except Exception as exc:
                    errors.append(f"event {ev.get('id')} err: {exc}")

    return {
        "status": "ok",
        "time": now_utc.isoformat(),
        "matches_scanned": scanned_count,
        "triggered_count": len(triggered_events),
        "events": triggered_events,
        "errors": errors,
    }
