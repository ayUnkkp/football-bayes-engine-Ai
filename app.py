import os
import re
import math
import json
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="DFIS Football Bayes Engine", version="2.1.0")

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

ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"


def supa_headers() -> Dict[str, str]:
    return {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "return=representation",
    }


def clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, float(val)))


def poisson_pmf(k: int, lam: float) -> float:
    lam = max(0.0005, float(lam))
    return (lam ** k) * math.exp(-lam) / math.factorial(k)


def dc_tau(x: int, y: int, lam_h: float, lam_a: float, rho: float = -0.11) -> float:
    if x == 0 and y == 0:
        return max(0.1, 1.0 - lam_h * lam_a * rho)
    if x == 0 and y == 1:
        return max(0.1, 1.0 + lam_h * rho)
    if x == 1 and y == 0:
        return max(0.1, 1.0 + lam_a * rho)
    if x == 1 and y == 1:
        return max(0.1, 1.0 - rho)
    return 1.0


def compute_outcome_and_matrix(
    lam_h_rem: float,
    lam_a_rem: float,
    cur_h: int = 0,
    cur_a: int = 0,
    use_dc: bool = False,
) -> Tuple[float, float, float, Dict[str, float]]:
    max_add = 10
    p_home = 0.0
    p_draw = 0.0
    p_away = 0.0
    raw_6x6: Dict[str, float] = {}
    total_mass = 0.0

    for dh in range(max_add + 1):
        ph = poisson_pmf(dh, lam_h_rem)
        for da in range(max_add + 1):
            pa = poisson_pmf(da, lam_a_rem)
            tau = dc_tau(dh, da, lam_h_rem, lam_a_rem) if (use_dc and cur_h == 0 and cur_a == 0) else 1.0
            prob = ph * pa * tau
            total_mass += prob

            fh = cur_h + dh
            fa = cur_a + da
            if fh > fa:
                p_home += prob
            elif fh == fa:
                p_draw += prob
            else:
                p_away += prob

            if fh <= 5 and fa <= 5:
                key = f"{fh}-{fa}"
                raw_6x6[key] = raw_6x6.get(key, 0.0) + prob

    if total_mass > 0:
        p_home /= total_mass
        p_draw /= total_mass
        p_away /= total_mass

    full_6x6: Dict[str, float] = {}
    for h in range(6):
        for a in range(6):
            k = f"{h}-{a}"
            val = (raw_6x6.get(k, 0.0) / total_mass) if total_mass > 0 else 0.0
            full_6x6[k] = round(val, 6)

    return round(p_home, 4), round(p_draw, 4), round(p_away, 4), full_6x6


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
        "home_bench": [],
        "away_bench": [],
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
            elif "shotsontarget" or "shots on target" in name:
                stats[f"sot_{suffix}"] = val_num
            elif "woncorners" or "corners" in name:
                stats[f"corners_{suffix}"] = val_num
            elif "saves" in name:
                stats[f"saves_{suffix}"] = val_num
            elif "foulscommitted" or "fouls" in name:
                stats[f"fouls_{suffix}"] = val_num
            elif "yellowcards" or "yellow cards" in name:
                stats[f"yellow_{suffix}"] = int(val_num)
            elif "redcards" or "red cards" in name:
                stats[f"red_{suffix}"] = int(val_num)
            elif "offsides" in name:
                stats[f"offsides_{suffix}"] = int(val_num)
            elif "passpct" or "pass accuracy" in name:
                stats[f"pass_pct_{suffix}"] = val_num

    rosters = summary_data.get("rosters") or []
    starter_count = 0
    for r in rosters:
        r_tid = str((r.get("team") or {}).get("id") or "")
        is_home = (r_tid == str(home_team_id)) if (r_tid and home_team_id) else (r.get("homeAway") == "home")
        bench_list: List[str] = []
        for player in r.get("roster") or []:
            ath = player.get("athlete") or {}
            p_name = ath.get("displayName") or ath.get("shortName") or ""
            pos = ((player.get("position") or {}).get("abbreviation")) or ""
            if player.get("starter"):
                starter_count += 1
            elif p_name:
                bench_list.append(f"{p_name}({pos})" if pos else p_name)
        if is_home:
            stats["home_bench"] = bench_list[:12]
        else:
            stats["away_bench"] = bench_list[:12]

    if starter_count >= 20:
        stats["lineup_confirmed"] = True

    return stats


async def evaluate_subs_and_explain_shift_with_ai(
    client: httpx.AsyncClient,
    league_cn: str,
    home_team: str,
    away_team: str,
    norm_status: str,
    stage_label: str,
    clock_label: str,
    home_score: int,
    away_score: int,
    box_stats: Dict[str, Any],
    new_events: List[Dict[str, Any]],
    prev_snap: Optional[Dict[str, Any]],
    curr_probs: Tuple[float, float, float],
    curr_lams: Tuple[float, float],
) -> Tuple[str, str]:
    """
    针对每一次快照生成 AI 概率变动归因解释（ai_analysis），并在出现换人时补充替补战力锐评（ai_sub_comment）。
    """
    p_h, p_d, p_a = curr_probs
    lam_h, lam_a = curr_lams
    new_subs = [e for e in new_events if e["type"] == "sub"]

    def build_fallback_analysis() -> Tuple[str, str]:
        sub_note = ""
        if new_subs:
            sub_note = "；".join(s.get("text_cn", "") for s in new_subs)

        if not prev_snap:
            return (
                f"赛前基准建立：{home_team}胜 {p_h*100:.1f}% / 平 {p_d*100:.1f}% / {away_team}胜 {p_a*100:.1f}%（预期进球 λ 主 {lam_h:.2f} vs 客 {lam_a:.2f}）。",
                sub_note,
            )

        prev_h = float(prev_snap.get("prob_home") or 0)
        prev_d = float(prev_snap.get("prob_draw") or 0)
        prev_a = float(prev_snap.get("prob_away") or 0)
        dh = (p_h - prev_h) * 100
        dd = (p_d - prev_d) * 100
        da = (p_a - prev_a) * 100

        reasons = []
        if new_events:
            reasons.append("受新事件影响（" + "；".join(e["text_cn"] for e in new_events) + "）")
        if norm_status in ("IN_PLAY", "PAUSED"):
            sot_h, sot_a = box_stats.get("sot_h") or 0, box_stats.get("sot_a") or 0
            poss_h, poss_a = box_stats.get("poss_h") or 50, box_stats.get("poss_a") or 50
            reasons.append(f"结合 {clock_label} 剩余时间衰减与场面数据（控球 {poss_h}%-{poss_a}%、射正 {sot_h}-{sot_a}）")
        elif norm_status == "FINISHED":
            reasons.append(f"终场比分定格 {home_score}-{away_score}，概率收敛至 100% 赛果")

        reason_str = "，".join(reasons) if reasons else "随时间推移与技术统计微调"
        text = (
            f"{reason_str}，概率变化为主胜 {dh:+.1f}%（至 {p_h*100:.1f}%）、"
            f"平局 {dd:+.1f}%（至 {p_d*100:.1f}%）、客胜 {da:+.1f}%（至 {p_a*100:.1f}%）。"
        )
        return text, sub_note

    if not GEMINI_API_KEY:
        return build_fallback_analysis()

    if prev_snap:
        prev_h = float(prev_snap.get("prob_home") or 0)
        prev_d = float(prev_snap.get("prob_draw") or 0)
        prev_a = float(prev_snap.get("prob_away") or 0)
        prob_diff_desc = (
            f"上一节点：主胜 {prev_h*100:.1f}% / 平 {prev_d*100:.1f}% / 客胜 {prev_a*100:.1f}%\n"
            f"当前节点：主胜 {p_h*100:.1f}% ({(p_h-prev_h)*100:+.1f}%) / "
            f"平 {p_d*100:.1f}% ({(p_d-prev_d)*100:+.1f}%) / "
            f"客胜 {p_a*100:.1f}% ({(p_a-prev_a)*100:+.1f}%)"
        )
    else:
        prob_diff_desc = f"首次建立基准：主胜 {p_h*100:.1f}% / 平 {p_d*100:.1f}% / 客胜 {p_a*100:.1f}%"

    events_desc = "\n".join(f"- {e['text_cn']}" for e in new_events) if new_events else "无新增进球/红黄牌/换人"
    stats_desc = (
        f"控球 {box_stats.get('poss_h')}%-{box_stats.get('poss_a')}%，"
        f"射门 {box_stats.get('shots_h')}-{box_stats.get('shots_a')}，"
        f"射正 {box_stats.get('sot_h')}-{box_stats.get('sot_a')}，"
        f"角球 {box_stats.get('corners_h')}-{box_stats.get('corners_a')}，"
        f"扑救 {box_stats.get('saves_h')}-{box_stats.get('saves_a')}，"
        f"红牌 {box_stats.get('red_h')}-{box_stats.get('red_a')}"
    )

    prompt = f"""你是职业足球量化分析师。请用精炼、有洞察力的中文解释本次概率变动的具体原因。
- 赛事：{league_cn} | {home_team}（主） vs {away_team}（客）
- 阶段与时间：{stage_label} · {clock_label} | 当前比分：{home_score}-{away_score}
- 剩余预期进球：主队 λ={lam_h:.2f}，客队 λ={lam_a:.2f}
- 概率变动情况：
{prob_diff_desc}
- 本阶段新增具体事件：
{events_desc}
- 当前全量技术统计：{stats_desc}

要求：
1. analysis_cn（50~95字）：清晰点明本次主胜/平局/客胜概率涨跌的核心驱动力（例如：哪方进球/红牌/伤退改变了比分预期、或因时间流逝导致平局/领先方胜率自然走高、或某队射正与角球持续围攻压制对手）。不要空话套话。
2. sub_comment_cn（仅当新增事件里包含换人/伤退时填写，否则留空字符串""）：结合球员真实星级对比分析上下场人员战力变化（不超过55字）。

严格返回合法 JSON：
{{
  "analysis_cn": "...",
  "sub_comment_cn": ""
}}"""

    try:
        resp = await client.post(
            f"{GEMINI_URL}?key={GEMINI_API_KEY}",
            timeout=10.0,
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.25,
                    "responseMimeType": "application/json",
                },
            },
        )
        if resp.status_code != 200:
            return build_fallback_analysis()

        data = resp.json()
        raw_text = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "{}")
        )
        parsed = json.loads(raw_text)
        analysis_cn = str(parsed.get("analysis_cn") or "").strip()
        sub_comment_cn = str(parsed.get("sub_comment_cn") or "").strip()
        if not analysis_cn:
            return build_fallback_analysis()
        return analysis_cn, sub_comment_cn
    except Exception:
        return build_fallback_analysis()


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
    """
    计算新增换人/伤退带来的累计战力修正倍率（供泊松 λ 计算使用）。
    """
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
    prompt = f"""评估以下换人/伤退对两队剩余战力的定量乘数增量（范围 -0.10 到 +0.10）：
赛事：{league_cn} | {home_team} vs {away_team} | 时间：{clock_label} | 比分：{home_score}-{away_score}
事件：
{sub_lines}
仅返回 JSON：{{"delta_h": 0.0, "delta_a": 0.0}}"""

    try:
        resp = await client.post(
            f"{GEMINI_URL}?key={GEMINI_API_KEY}",
            timeout=8.0,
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


def estimate_base_lambdas(comp: Dict[str, Any], home_comp: Dict[str, Any], away_comp: Dict[str, Any]) -> Tuple[float, float]:
    lam_h = 1.48
    lam_a = 1.18

    def record_win_rate(c_obj: Dict[str, Any]) -> Optional[float]:
        recs = c_obj.get("records") or []
        if not recs:
            return None
        summary = str(recs[0].get("summary") or "")
        parts = summary.split("-")
        if len(parts) >= 3:
            try:
                w, d, l = int(parts[0]), int(parts[1]), int(parts[2])
                tot = w + d + l
                if tot > 0:
                    return (w + 0.5 * d) / tot
            except ValueError:
                return None
        return None

    wr_h = record_win_rate(home_comp)
    wr_a = record_win_rate(away_comp)
    if wr_h is not None and wr_a is not None:
        diff = clamp(wr_h - wr_a, -0.45, 0.45)
        lam_h *= (1.0 + 0.35 * diff)
        lam_a *= (1.0 - 0.30 * diff)

    return round(clamp(lam_h, 0.45, 3.4), 3), round(clamp(lam_a, 0.35, 3.1), 3)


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
    eff_min = max(0, min(90, minute))
    rem_frac = max(0.02, (90.0 - eff_min) / 90.0) if minute < 90 else 0.025

    sot_h = float(stats.get("sot_h") or 0)
    sot_a = float(stats.get("sot_a") or 0)
    shots_h = float(stats.get("shots_h") or 0)
    shots_a = float(stats.get("shots_a") or 0)
    sot_diff = sot_h - sot_a
    non_sot_diff = (shots_h - sot_h) - (shots_a - sot_a)

    sot_mod_h = clamp(1.0 + 0.024 * sot_diff + 0.005 * non_sot_diff, 0.80, 1.25)
    sot_mod_a = clamp(1.0 - 0.024 * sot_diff - 0.005 * non_sot_diff, 0.80, 1.25)

    poss_h = float(stats.get("poss_h") if stats.get("poss_h") is not None else 50.0)
    poss_a = float(stats.get("poss_a") if stats.get("poss_a") is not None else 50.0)
    poss_diff = (poss_h - poss_a) / 100.0

    cor_h = float(stats.get("corners_h") or 0)
    cor_a = float(stats.get("corners_a") or 0)
    off_h = float(stats.get("offsides_h") or 0)
    off_a = float(stats.get("offsides_a") or 0)

    atk_mod_h = clamp(1.0 + 0.14 * poss_diff + 0.011 * (cor_h - cor_a) + 0.006 * (off_h - off_a), 0.84, 1.20)
    atk_mod_a = clamp(1.0 - 0.14 * poss_diff - 0.011 * (cor_h - cor_a) - 0.006 * (off_h - off_a), 0.84, 1.20)

    sv_h = float(stats.get("saves_h") or 0)
    sv_a = float(stats.get("saves_a") or 0)
    def_mod_h = clamp(1.0 + 0.015 * sv_h, 0.90, 1.14)
    def_mod_a = clamp(1.0 + 0.015 * sv_a, 0.90, 1.14)

    yel_h = float(stats.get("yellow_h") or 0)
    yel_a = float(stats.get("yellow_a") or 0)
    fl_h = float(stats.get("fouls_h") or 0)
    fl_a = float(stats.get("fouls_a") or 0)
    disc_gain_h = clamp(1.0 + 0.008 * yel_a + 0.0015 * max(0.0, fl_a - fl_h), 0.95, 1.08)
    disc_gain_a = clamp(1.0 + 0.008 * yel_h + 0.0015 * max(0.0, fl_h - fl_a), 0.95, 1.08)

    red_h = int(stats.get("red_h") or 0)
    red_a = int(stats.get("red_a") or 0)
    dyn_mod_h = (0.72 ** red_h) * (1.18 ** red_a)
    dyn_mod_a = (0.72 ** red_a) * (1.18 ** red_h)

    if eff_min >= 60:
        if hs < as_:
            dyn_mod_h *= 1.10
            dyn_mod_a *= 1.04
        elif as_ < hs:
            dyn_mod_a *= 1.10
            dyn_mod_h *= 1.04

    lam_h_rem = round(
        max(0.01, base_lam_h * rem_frac * sot_mod_h * atk_mod_h * disc_gain_h * cum_sub_mod_h * dyn_mod_h / def_mod_a),
        3,
    )
    lam_a_rem = round(
        max(0.01, base_lam_a * rem_frac * sot_mod_a * atk_mod_a * disc_gain_a * cum_sub_mod_a * dyn_mod_a / def_mod_h),
        3,
    )

    meta_extra = {
        "dyn_mod_h": round(dyn_mod_h, 3),
        "dyn_mod_a": round(dyn_mod_a, 3),
        "bench_mod_h": round(cum_sub_mod_h, 3),
        "bench_mod_a": round(cum_sub_mod_a, 3),
        "sot_mod_h": round(sot_mod_h, 3),
        "sot_mod_a": round(sot_mod_a, 3),
        "atk_mod_h": round(atk_mod_h, 3),
        "atk_mod_a": round(atk_mod_a, 3),
        "def_mod_h": round(def_mod_h, 3),
        "def_mod_a": round(def_mod_a, 3),
        "disc_gain_h": round(disc_gain_h, 3),
        "disc_gain_a": round(disc_gain_a, 3),
    }
    return lam_h_rem, lam_a_rem, meta_extra


async def fetch_existing_data(client: httpx.AsyncClient) -> Tuple[Dict[str, dict], Dict[str, List[dict]]]:
    m_res = await client.get(
        f"{SUPABASE_URL}/rest/v1/matches_history?select=*&order=match_date.desc&limit=250",
        headers=supa_headers(),
    )
    s_res = await client.get(
        f"{SUPABASE_URL}/rest/v1/prediction_snapshots?select=*&order=created_at.asc&limit=2500",
        headers=supa_headers(),
    )
    matches_map: Dict[str, dict] = {}
    if m_res.status_code == 200:
        for row in m_res.json():
            matches_map[row["match_id"]] = row

    snaps_map: Dict[str, List[dict]] = {}
    if s_res.status_code == 200:
        for row in s_res.json():
            snaps_map.setdefault(row["match_id"], []).append(row)

    return matches_map, snaps_map


@app.get("/")
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "DFIS Bayes Engine V2.1",
        "ai_enabled": bool(GEMINI_API_KEY),
        "time": datetime.now(timezone.utc).isoformat(),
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

    start_dt = now_utc - timedelta(hours=36)
    end_dt = now_utc + timedelta(days=4)
    date_range = f"{start_dt.strftime('%Y%m%d')}-{end_dt.strftime('%Y%m%d')}"

    scanned_count = 0
    triggered_events: List[Dict[str, Any]] = []
    errors: List[str] = []

    async with httpx.AsyncClient(timeout=18.0) as client:
        existing_matches, existing_snaps = await fetch_existing_data(client)

        for league_slug, league_cn in LEAGUES:
            try:
                sb_url = f"{ESPN_BASE}/{league_slug}/scoreboard?dates={date_range}"
                resp = await client.get(sb_url)
                if resp.status_code != 200:
                    errors.append(f"{league_slug} scoreboard HTTP {resp.status_code}")
                    continue
                sb_json = resp.json()
            except Exception as exc:
                errors.append(f"{league_slug} scoreboard err: {exc}")
                continue

            for ev in sb_json.get("events") or []:
                scanned_count += 1
                raw_id = str(ev.get("id") or "")
                match_id = f"espn_{raw_id}"
                comps = ev.get("competitions") or []
                if not comps:
                    continue
                comp = comps[0]
                competitors = comp.get("competitors") or []
                if len(competitors) < 2:
                    continue

                home_comp = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
                away_comp = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])

                home_team = (home_comp.get("team") or {}).get("displayName") or "主队"
                away_team = (away_comp.get("team") or {}).get("displayName") or "客队"
                home_team_id = str((home_comp.get("team") or {}).get("id") or "")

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

                match_date = ev.get("date") or now_utc.isoformat()
                prev_match = existing_matches.get(match_id)
                match_snaps = existing_snaps.get(match_id) or []
                last_snap = match_snaps[-1] if match_snaps else None
                prev_meta = ((last_snap.get("top_scores") or {}).get("_dfis_meta") or {}) if last_snap else {}

                if not prev_match:
                    base_h, base_a = estimate_base_lambdas(comp, home_comp, away_comp)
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
                    }
                    await client.post(
                        f"{SUPABASE_URL}/rest/v1/matches_history",
                        headers=supa_headers(),
                        json=new_row,
                    )
                    prev_match = new_row
                else:
                    base_h, base_a = estimate_base_lambdas(comp, home_comp, away_comp)

                need_summary = False
                trigger_reason = ""

                if norm_status == "SCHEDULED":
                    if not last_snap:
                        need_summary = True
                        trigger_reason = "赛前基准预测"
                    else:
                        last_ts_str = last_snap.get("created_at")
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

                        if (0 <= mins_to_ko <= 90 and not prev_meta.get("lineup_confirmed")) or hours_elapsed >= 6.0:
                            need_summary = True
                            trigger_reason = "赛前情报/首发核查"

                elif norm_status in ("IN_PLAY", "PAUSED"):
                    need_summary = True

                elif norm_status == "FINISHED":
                    if prev_match.get("status") != "FINISHED" or not any(
                        "完赛" in str(s.get("stage_label") or "") for s in match_snaps
                    ):
                        need_summary = True
                        trigger_reason = "完赛终盘汇总"

                if not need_summary:
                    continue

                try:
                    sum_url = f"{ESPN_BASE}/{league_slug}/summary?event={raw_id}"
                    s_resp = await client.get(sum_url)
                    summary_data = s_resp.json() if s_resp.status_code == 200 else {}
                except Exception as exc:
                    errors.append(f"{match_id} summary err: {exc}")
                    summary_data = {}

                box_stats = extract_all_boxscore_stats(summary_data, home_team_id)
                all_events = extract_concrete_events(summary_data, home_team_id, home_team, away_team)
                prev_seen_uids = set(prev_meta.get("seen_event_uids") or [])
                new_events = [e for e in all_events if e["uid"] not in prev_seen_uids]
                current_seen_uids = [e["uid"] for e in all_events]

                minute_val, clock_label = parse_clock_info(status_obj, norm_status)

                if norm_status == "SCHEDULED" and trigger_reason == "赛前情报/首发核查":
                    if box_stats["lineup_confirmed"] and not prev_meta.get("lineup_confirmed"):
                        trigger_reason = "官方首发公布修正"
                    elif last_snap:
                        last_ts_str = last_snap.get("created_at")
                        try:
                            last_dt = datetime.fromisoformat(str(last_ts_str).replace("Z", "+00:00"))
                            if (now_utc - last_dt).total_seconds() < 6 * 3600:
                                continue
                        except Exception:
                            pass
                        trigger_reason = "赛前定时校准"

                if norm_status in ("IN_PLAY", "PAUSED"):
                    prev_score_pair = (int(prev_match.get("home_score") or 0), int(prev_match.get("away_score") or 0))
                    curr_score_pair = (home_score, away_score)
                    score_changed = curr_score_pair != prev_score_pair
                    status_changed = prev_match.get("status") != norm_status

                    last_min = int(last_snap.get("minute") or 0) if last_snap else -1
                    bucket_changed = (minute_val // 15) != (last_min // 15)
                    late_game_tick = (minute_val >= 75 and minute_val != last_min)

                    if new_events:
                        types_present = {e["type"] for e in new_events}
                        has_injury = any(e.get("is_injury") for e in new_events)
                        if "goal" in types_present:
                            trigger_reason = "进球事件更新"
                        elif "red_card" in types_present:
                            trigger_reason = "红牌事件更新"
                        elif has_injury:
                            trigger_reason = "伤退换人更新"
                        elif "sub" in types_present:
                            trigger_reason = "换人调整更新"
                        elif "yellow_card" in types_present:
                            trigger_reason = "黄牌事件更新"
                        else:
                            trigger_reason = "关键事件触发"
                    elif score_changed:
                        trigger_reason = "比分变化更新"
                    elif norm_status == "PAUSED" and status_changed:
                        trigger_reason = "中场休息节点"
                    elif status_changed and norm_status == "IN_PLAY":
                        trigger_reason = "下半场开球节点"
                    elif late_game_tick:
                        trigger_reason = f"尾声逐分钟监控 ({clock_label})"
                    elif bucket_changed:
                        trigger_reason = f"阶段时间节点 ({clock_label})"
                    else:
                        continue

                # 1. 计算累计替补/伤退战力倍率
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

                # 2. 计算本节点预期进球与胜平负概率
                h_mod = float(prev_match.get("ai_home_mod") or 1.0)
                a_mod = float(prev_match.get("ai_away_mod") or 1.0)
                tot_mod = float(prev_match.get("total_goals_mod") or 1.0)
                adj_base_h = round(base_h * h_mod * tot_mod, 3)
                adj_base_a = round(base_a * a_mod * tot_mod, 3)

                if norm_status == "SCHEDULED":
                    lam_h, lam_a = adj_base_h, adj_base_a
                    p_h, p_d, p_a, score_matrix = compute_outcome_and_matrix(lam_h, lam_a, 0, 0, use_dc=True)
                    live_extra = {}
                    event_desc = "赛前尚未开赛，完成攻防底盘与 Dixon-Coles 相关性推演"
                elif norm_status == "FINISHED":
                    lam_h, lam_a = 0.0, 0.0
                    p_h = 1.0 if home_score > away_score else 0.0
                    p_d = 1.0 if home_score == away_score else 0.0
                    p_a = 1.0 if away_score > home_score else 0.0
                    score_matrix = {f"{h}-{a}": (1.0 if (h == home_score and a == away_score) else 0.0) for h in range(6) for a in range(6)}
                    live_extra = {}
                    event_desc = " ｜ ".join(e["text_cn"] for e in new_events) if new_events else f"全场比赛结束，终场比分 {home_score} - {away_score}"
                else:
                    lam_h, lam_a, live_extra = compute_full_live_bayesian_lambdas(
                        base_lam_h=adj_base_h,
                        base_lam_a=adj_base_a,
                        minute=minute_val,
                        hs=home_score,
                        as_=away_score,
                        stats=box_stats,
                        cum_sub_mod_h=cum_sub_h,
                        cum_sub_mod_a=cum_sub_a,
                    )
                    p_h, p_d, p_a, score_matrix = compute_outcome_and_matrix(
                        lam_h, lam_a, home_score, away_score, use_dc=False
                    )
                    event_desc = (
                        " ｜ ".join(e["text_cn"] for e in new_events)
                        if new_events
                        else f"{clock_label} 全量技术统计节点扫描（无新增进球/红黄牌/换人）"
                    )

                # 3. 让 AI 对本次概率变化进行全面因果分析
                ai_analysis_text, ai_sub_comment = await evaluate_subs_and_explain_shift_with_ai(
                    client=client,
                    league_cn=league_cn,
                    home_team=home_team,
                    away_team=away_team,
                    norm_status=norm_status,
                    stage_label=trigger_reason,
                    clock_label=clock_label,
                    home_score=home_score,
                    away_score=away_score,
                    box_stats=box_stats,
                    new_events=new_events,
                    prev_snap=last_snap,
                    curr_probs=(p_h, p_d, p_a),
                    curr_lams=(lam_h, lam_a),
                )

                rationale_desc = (
                    f"当前比分 {home_score}-{away_score}（{clock_label}），"
                    f"剩余预期进球 λ_主={lam_h:.2f} / λ_客={lam_a:.2f}，"
                    f"胜平负为主 {p_h*100:.1f}% / 平 {p_d*100:.1f}% / 客 {p_a*100:.1f}%。"
                )

                meta_payload: Dict[str, Any] = {
                    "clock_label": clock_label,
                    "lam_h": lam_h,
                    "lam_a": lam_a,
                    "lam_total": round(lam_h + lam_a, 3),
                    "lineup_confirmed": box_stats["lineup_confirmed"],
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
                    "ai_sub_comment": ai_sub_comment or prev_meta.get("ai_sub_comment", ""),
                    "rationale_desc": rationale_desc,
                    "flags": ["ok"],
                }
                meta_payload.update(live_extra)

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
                await client.post(
                    f"{SUPABASE_URL}/rest/v1/prediction_snapshots",
                    headers=supa_headers(),
                    json=snap_row,
                )

                await client.patch(
                    f"{SUPABASE_URL}/rest/v1/matches_history?match_id=eq.{match_id}",
                    headers=supa_headers(),
                    json={
                        "status": norm_status,
                        "home_score": home_score,
                        "away_score": away_score,
                    },
                )

                triggered_events.append({
                    "match_id": match_id,
                    "match": f"{home_team} vs {away_team}",
                    "stage": trigger_reason,
                    "clock": clock_label,
                    "ai_analysis": ai_analysis_text,
                })

    return {
        "status": "ok",
        "time": now_utc.isoformat(),
        "matches_scanned": scanned_count,
        "triggered_count": len(triggered_events),
        "events": triggered_events,
        "errors": errors,
    }
