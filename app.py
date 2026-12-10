import os
import re
import json
import math
import requests
from datetime import datetime, timezone, timedelta
from fastapi import FastAPI
from supabase import create_client, Client

app = FastAPI(title="DFIS BayesPoisson Engine")

# =========================================================================
# 1. 环境变量与外部配置加载（DFIS V1.0: 统一计算入口，禁止市场赔率输入）
# =========================================================================
SUPABASE_URL = os.environ.get("SUPABASE_URL", "").strip().strip('"').strip("'").rstrip("/")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "").strip().strip('"').strip("'")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip().strip('"').strip("'")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash"
ENABLE_GOOGLE_SEARCH = os.environ.get("ENABLE_GOOGLE_SEARCH", "true").strip().lower() in ("1", "true", "yes", "on")

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

LEAGUES = {
    "uefa.champions": "Champions League",
    "eng.1": "Premier League",
    "esp.1": "La Liga",
    "ita.1": "Serie A",
    "ger.1": "Bundesliga",
    "fra.1": "Ligue 1",
}


def load_team_aliases() -> dict:
    if os.path.exists("aliases.json"):
        try:
            with open("aliases.json", "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


TEAM_ALIASES = load_team_aliases()

LEAGUE_AVG_GOALS = 1.35
BETA_0 = math.log(LEAGUE_AVG_GOALS)
BETA_H = math.log(1.12)
DIXON_COLES_RHO = -0.11


def normalize_team_name(raw_name: str) -> str:
    return TEAM_ALIASES.get(raw_name, raw_name)


def espn_get(path_and_query: str, timeout: int = 10) -> dict:
    """不伪装浏览器 User-Agent（避免触发 Akamai 403），并支持备用域名切换"""
    last_resp = None
    for host in ("https://site.api.espn.com", "https://site.web.api.espn.com"):
        resp = requests.get(f"{host}{path_and_query}", timeout=timeout)
        last_resp = resp
        if resp.status_code in (403, 429):
            continue
        resp.raise_for_status()
        return resp.json()
    if last_resp is not None:
        last_resp.raise_for_status()
    return {}


# =========================================================================
# 2. 自动地理编码与实时天气接口（缺失明确标记，不编造）
# =========================================================================
def fetch_match_weather(home_prior: dict, venue_city: str, match_dt: datetime) -> tuple[float, str]:
    lat = home_prior.get("lat")
    lon = home_prior.get("lon")

    if (lat is None or lon is None) and venue_city:
        try:
            geo_resp = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": venue_city, "count": 1, "language": "en", "format": "json"},
                timeout=6,
            )
            geo_resp.raise_for_status()
            results = geo_resp.json().get("results", [])
            if results:
                lat = round(float(results[0]["latitude"]), 4)
                lon = round(float(results[0]["longitude"]), 4)
                home_prior["lat"] = lat
                home_prior["lon"] = lon
                try:
                    supabase.table("team_bayesian_priors").update(
                        {"lat": lat, "lon": lon}
                    ).eq("team_name", home_prior["team_name"]).execute()
                except Exception:
                    pass
        except Exception:
            return 1.0, "天气数据缺失(地理编码失败)"

    if lat is None or lon is None:
        return 1.0, "天气数据缺失(无坐标)"

    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        f"&hourly=temperature_2m,precipitation,wind_speed_10m&timezone=UTC&forecast_days=5"
    )
    try:
        resp = requests.get(url, timeout=6)
        resp.raise_for_status()
        hourly = resp.json().get("hourly", {})
        times = hourly.get("time", [])
        target_hour = match_dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:00")
        if target_hour not in times:
            return 1.0, "天气数据缺失(开球时段无预报)"

        idx = times.index(target_hour)
        temp = hourly["temperature_2m"][idx]
        precip = float(hourly["precipitation"][idx] or 0.0)
        wind = float(hourly["wind_speed_10m"][idx] or 0.0)

        weather_mod = 1.0
        tag = f"{temp}°C"
        if precip >= 2.5 or wind >= 38.0:
            weather_mod = 0.89
            tag += f" 强风雨(降水{precip}mm/风速{wind}km/h)"
        elif precip >= 0.6 or wind >= 26.0:
            weather_mod = 0.95
            tag += f" 小雨有风(降水{precip}mm)"
        else:
            tag += " 天气良好"
        return weather_mod, tag
    except Exception:
        return 1.0, "天气数据缺失(接口异常)"


# =========================================================================
# 3. Gemini 情报与替补席板凳深度评估（支持可选 Google Search + 强容错）
# =========================================================================
def _extract_json_object(raw_text: str) -> dict | None:
    if not raw_text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", raw_text, flags=re.IGNORECASE).replace("```", "").strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    start = cleaned.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = cleaned[start : i + 1]
                try:
                    obj = json.loads(candidate)
                    if isinstance(obj, dict):
                        return obj
                except Exception:
                    return None
    return None


def _safe_float(val, default: float) -> float:
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except Exception:
        return default


def call_gemini_json_full(
    prompt: str,
    fallback_sum: str,
    mod_min: float = 0.86,
    mod_max: float = 1.14,
    use_search: bool = False,
) -> dict:
    default_res = {
        "home_mod": 1.0,
        "away_mod": 1.0,
        "total_mod": 1.0,
        "home_bench_boost": 1.03,
        "away_bench_boost": 1.03,
        "summary": fallback_sum,
    }
    if not GEMINI_API_KEY:
        default_res["summary"] = f"{fallback_sum}（未配置 GEMINI_API_KEY，按 1.0 中性推演）"
        return default_res

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    gen_config: dict = {"temperature": 0.15}
    if not use_search:
        gen_config["responseMimeType"] = "application/json"

    payload: dict = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": gen_config,
    }
    if use_search:
        payload["tools"] = [{"google_search": {}}]

    try:
        resp = requests.post(url, json=payload, timeout=20 if use_search else 14)
        resp.raise_for_status()
        data = resp.json()

        candidates = data.get("candidates") or []
        parts = (candidates[0].get("content") or {}).get("parts") or [] if candidates else []
        text = "".join(str(p.get("text") or "") for p in parts).strip()

        parsed = _extract_json_object(text)
        if not parsed:
            default_res["summary"] = f"{fallback_sum}（输出非标准 JSON，已安全回退 1.0 防硬猜）"
            return default_res

        evidence_ok = bool(parsed.get("has_recent_evidence", False))
        raw_h = _safe_float(parsed.get("home_mod", 1.0), 1.0)
        raw_a = _safe_float(parsed.get("away_mod", 1.0), 1.0)
        raw_t = _safe_float(parsed.get("total_mod", 1.0), 1.0)
        raw_hb = _safe_float(parsed.get("home_bench_boost", 1.03), 1.03)
        raw_ab = _safe_float(parsed.get("away_bench_boost", 1.03), 1.03)

        if use_search and not evidence_ok:
            h_mod, a_mod, t_mod = 1.0, 1.0, 1.0
        else:
            h_mod = max(mod_min, min(mod_max, raw_h))
            a_mod = max(mod_min, min(mod_max, raw_a))
            t_mod = max(0.90, min(1.08, raw_t))

        hb = max(1.00, min(1.10, raw_hb))
        ab = max(1.00, min(1.10, raw_ab))

        raw_sum = str(parsed.get("summary") or "").strip()[:200] or fallback_sum
        search_tag = "[联网核实]" if use_search else "[本地推演]"
        if use_search and not evidence_ok:
            raw_sum = f"未检索到明确新增伤停/轮换依据，按中性基准推演。{raw_sum}"

        return {
            "home_mod": round(h_mod, 3),
            "away_mod": round(a_mod, 3),
            "total_mod": round(t_mod, 3),
            "home_bench_boost": round(hb, 3),
            "away_bench_boost": round(ab, 3),
            "summary": f"{search_tag}{raw_sum}",
        }
    except Exception:
        default_res["summary"] = f"{fallback_sum}（检索或请求超时，已安全回退 1.0 防硬猜）"
        return default_res


def analyze_prematch_with_gemini(
    home_team: str, away_team: str, league: str, match_date: str, weather_tag: str
) -> dict:
    now_utc_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    search_instruction = (
        f"当前时间：{now_utc_str}。请使用 Google Search 搜索本场比赛（{league}：{home_team} vs {away_team}，开球 {match_date}）"
        f"近几天最新的官方/权威伤病名单、停赛、轮换或密集赛程新闻；切勿把历史旧闻当成当前伤停，若搜不到明确近期依据请将 has_recent_evidence 设为 false 且倍率填 1.0。\n"
        if ENABLE_GOOGLE_SEARCH
        else ""
    )
    prompt = (
        f"你是一名严格遵循 DFIS 方法论的足球量化分析师。请分析：{league}，{home_team}（主）vs {away_team}（客），开球时间 {match_date}，比赛地天气：{weather_tag or '未记录'}。\n"
        f"{search_instruction}"
        f"规则：1.只基于客观伤停、轮换、赛程密度与战术对位评估，不吹捧名气，不参考赔率；"
        f"2.天气已由程序单独计算修正系数，请勿在 total_mod 中重复扣减天气影响；"
        f"3.核心球员缺阵需看位置替代能力，勿重复扣减同一因素。\n"
        f"输出修正倍率：\n"
        f"- has_recent_evidence: true/false\n"
        f"- home_mod: 主队进攻修正（0.86 ~ 1.14，无明确证据为 1.0）\n"
        f"- away_mod: 客队进攻修正（0.86 ~ 1.14，无明确证据为 1.0）\n"
        f"- total_mod: 战术/赛程节奏修正（0.90 ~ 1.08，无明确证据为 1.0）\n"
        f"- home_bench_boost: 主队常规板凳深度潜力（1.00 ~ 1.10，默认 1.03）\n"
        f"- away_bench_boost: 客队常规板凳深度潜力（1.00 ~ 1.10，默认 1.03）\n"
        f"- summary: 85字以内中文精炼情报摘要。\n"
        f'严格返回 JSON：{{"has_recent_evidence": false, "home_mod": 1.0, "away_mod": 1.0, "total_mod": 1.0, "home_bench_boost": 1.03, "away_bench_boost": 1.03, "summary": "..."}}'
    )
    res = call_gemini_json_full(prompt, "情报待补充，按基础战力模型推演", 0.86, 1.14, use_search=ENABLE_GOOGLE_SEARCH)
    if weather_tag:
        res["summary"] = f"【{weather_tag}】{res['summary']}"
    return res


def analyze_lineup_with_gemini(
    home_team: str,
    away_team: str,
    league: str,
    home_starters: list[str],
    away_starters: list[str],
    home_subs: list[str],
    away_subs: list[str],
    weather_tag: str,
) -> dict:
    search_instruction = (
        f"若需核对首发与替补名单中是否有关键主力缺阵、伤退或刚复出，可使用 Google Search 核实 {home_team} 与 {away_team} 近期阵容状态；"
        f"不确定时将 has_recent_evidence 设为 false 且主场/客场倍率填 1.0，但请根据列出的替补球员名单客观评估双方替补席生力军潜力（home_bench_boost / away_bench_boost）。\n"
        if ENABLE_GOOGLE_SEARCH
        else ""
    )
    prompt = (
        f"你是一名严格遵循 DFIS 方法论的足球量化分析师。{league}【{home_team}（主）vs {away_team}（客）】官方首发已公布，天气：{weather_tag or '未记录'}。\n"
        f"【{home_team} 首发11人】：{', '.join(home_starters)}\n"
        f"【{home_team} 替补席】：{', '.join(home_subs) or '未列出'}\n"
        f"【{away_team} 首发11人】：{', '.join(away_starters)}\n"
        f"【{away_team} 替补席】：{', '.join(away_subs) or '未列出'}\n"
        f"{search_instruction}"
        f"规则：1.重点核对核心进攻/中场/后卫/门将是否缺阵或轮换；"
        f"2.评估双方替补席板凳深度（替补攻击手质量与改变战局能力）：普通为 1.02~1.03，板凳极深可给 1.06~1.10，单薄给 1.00~1.01；"
        f"3.天气已单独修正，勿重复扣减。\n"
        f"输出修正倍率：\n"
        f"- has_recent_evidence: true/false\n"
        f"- home_mod: 主队首发修正（0.84 ~ 1.16，正常为 1.0）\n"
        f"- away_mod: 客队首发修正（0.84 ~ 1.16，正常为 1.0）\n"
        f"- total_mod: 节奏修正（0.90 ~ 1.08，正常为 1.0）\n"
        f"- home_bench_boost: 主队替补席生力军增益潜力（1.00 ~ 1.10）\n"
        f"- away_bench_boost: 客队替补席生力军增益潜力（1.00 ~ 1.10）\n"
        f"- summary: 90字以内中文首发与替补席解读。\n"
        f'严格返回 JSON：{{"has_recent_evidence": true, "home_mod": 1.0, "away_mod": 1.0, "total_mod": 1.0, "home_bench_boost": 1.03, "away_bench_boost": 1.03, "summary": "..."}}'
    )
    res = call_gemini_json_full(prompt, "官方首发已确认，按常规主力强度推演", 0.84, 1.16, use_search=ENABLE_GOOGLE_SEARCH)
    prefix = f"首发确认·{weather_tag}" if weather_tag else "首发确认"
    res["summary"] = f"【{prefix}】{res['summary']}"
    return res


# =========================================================================
# 4. 贝叶斯战力读取、赛后更新与评价指标记录（DFIS V1.0 第七/八阶段）
# =========================================================================
def get_or_init_team_prior(team_name: str, league: str) -> dict:
    res = supabase.table("team_bayesian_priors").select("*").eq("team_name", team_name).execute()
    if res.data:
        return res.data[0]
    new_team = {
        "team_name": team_name,
        "league": league,
        "attack_mean": LEAGUE_AVG_GOALS,
        "attack_var": 0.35,
        "defense_mean": LEAGUE_AVG_GOALS,
        "defense_var": 0.35,
    }
    supabase.table("team_bayesian_priors").upsert(new_team).execute()
    return new_team


def record_post_match_evaluation(match_id: str, home_goals: int, away_goals: int):
    try:
        snaps = (
            supabase.table("prediction_snapshots")
            .select("prob_home,prob_draw,prob_away,stage_label")
            .eq("match_id", match_id)
            .order("created_at", desc=False)
            .limit(1)
            .execute()
        )
        if not snaps.data:
            return
        s = snaps.data[0]
        p_h = float(s.get("prob_home") or 0.0)
        p_d = float(s.get("prob_draw") or 0.0)
        p_a = float(s.get("prob_away") or 0.0)

        if home_goals > away_goals:
            o_h, o_d, o_a, actual_idx = 1.0, 0.0, 0.0, 0
        elif home_goals == away_goals:
            o_h, o_d, o_a, actual_idx = 0.0, 1.0, 0.0, 1
        else:
            o_h, o_d, o_a, actual_idx = 0.0, 0.0, 1.0, 2

        brier = ((p_h - o_h) ** 2 + (p_d - o_d) ** 2 + (p_a - o_a) ** 2) / 3.0
        p_actual = max(1e-6, [p_h, p_d, p_a][actual_idx])
        log_loss = -math.log(p_actual)

        pred_idx = [p_h, p_d, p_a].index(max(p_h, p_d, p_a))
        is_hit = (pred_idx == actual_idx)
        print(f"[赛后校准] {match_id} ({home_goals}-{away_goals}) | 命中={is_hit} | BS={brier:.4f} | LL={log_loss:.4f}")
    except Exception:
        pass


def update_bayesian_after_match(match_id: str, home_team: str, away_team: str, home_goals: int, away_goals: int, league: str):
    record_post_match_evaluation(match_id, home_goals, away_goals)

    h = get_or_init_team_prior(home_team, league)
    a = get_or_init_team_prior(away_team, league)

    drift = 0.004
    h_att_v = min(0.40, float(h["attack_var"]) + drift)
    h_def_v = min(0.40, float(h["defense_var"]) + drift)
    a_att_v = min(0.40, float(a["attack_var"]) + drift)
    a_def_v = min(0.40, float(a["defense_var"]) + drift)

    home_adv = math.exp(BETA_H)
    obs_h_att = (home_goals / home_adv) * (LEAGUE_AVG_GOALS / max(0.5, float(a["defense_mean"])))
    obs_a_att = away_goals * (LEAGUE_AVG_GOALS / max(0.5, float(h["defense_mean"])))

    def bayes_step(pm, pv, obs):
        post_v = 1.0 / (1.0 / pv + 1.0)
        post_m = post_v * (pm / pv + obs)
        return round(post_m, 4), round(post_v, 4)

    nh_am, nh_av = bayes_step(float(h["attack_mean"]), h_att_v, obs_h_att)
    nh_dm, nh_dv = bayes_step(float(h["defense_mean"]), h_def_v, obs_a_att)
    na_am, na_av = bayes_step(float(a["attack_mean"]), a_att_v, obs_a_att)
    na_dm, na_dv = bayes_step(float(a["defense_mean"]), a_def_v, obs_h_att)

    now_iso = datetime.now(timezone.utc).isoformat()
    supabase.table("team_bayesian_priors").upsert([
        {
            "team_name": home_team,
            "league": h.get("league") or league,
            "attack_mean": nh_am,
            "attack_var": nh_av,
            "defense_mean": nh_dm,
            "defense_var": nh_dv,
            "updated_at": now_iso,
        },
        {
            "team_name": away_team,
            "league": a.get("league") or league,
            "attack_mean": na_am,
            "attack_var": na_av,
            "defense_mean": na_dm,
            "defense_var": na_dv,
            "updated_at": now_iso,
        },
    ]).execute()


# =========================================================================
# 5. DFIS 对数线性 λ + 动态强度 + 体能/替补 + 攻防统计/扑救 + 矩阵
# =========================================================================
def poisson_pmf(k: int, lam: float) -> float:
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return (lam ** k) * math.exp(-lam) / math.factorial(k)


def dixon_coles_tau(x: int, y: int, lam_h: float, lam_a: float) -> float:
    rho = DIXON_COLES_RHO
    if x == 0 and y == 0:
        return max(0.1, 1.0 - lam_h * lam_a * rho)
    elif x == 0 and y == 1:
        return max(0.1, 1.0 + lam_h * rho)
    elif x == 1 and y == 0:
        return max(0.1, 1.0 + lam_a * rho)
    elif x == 1 and y == 1:
        return max(0.1, 1.0 - rho)
    return 1.0


def compute_sot_dominance_mods(minute: int, espn_state: dict) -> tuple[float, float]:
    """根据滚球实时射正数（Shots on Target）计算 0.90~1.12 阻尼修正倍率"""
    if minute < 10:
        return 1.0, 1.0
    sot_h = espn_state.get("sot_home")
    sot_a = espn_state.get("sot_away")
    if sot_h is None or sot_a is None:
        return 1.0, 1.0
    total_sot = int(sot_h) + int(sot_a)
    if total_sot < 2:
        return 1.0, 1.0

    share_h = int(sot_h) / total_sot
    share_a = int(sot_a) / total_sot

    mod_h = max(0.90, min(1.12, 1.0 + 0.25 * (share_h - 0.5)))
    mod_a = max(0.90, min(1.12, 1.0 + 0.25 * (share_a - 0.5)))
    return round(mod_h, 4), round(mod_a, 4)


def compute_stats_and_defense_mods(minute: int, espn_state: dict) -> tuple[float, float, float, float, str]:
    """
    结合角球、对手射门与己方扑救、防守动作及犯规计算滚球 λ 修正倍率：
    - 扑救结合对手射门：门将扑救多且状态在线时，对对手 λ 施加轻度抑制（约 0.97~0.98）；
    - 严格控制各分项微调幅度，防止与射正压制（sot_dominance）重复叠高。
    """
    if minute < 10:
        return 1.0, 1.0, 1.0, 1.0, "开局10分钟内统计样本较少(1.00)"

    notes = []

    ch, ca = espn_state.get("corners_home"), espn_state.get("corners_away")
    if ch is not None and ca is not None and (int(ch) + int(ca)) >= 3:
        tot_c = int(ch) + int(ca)
        share_ch = int(ch) / tot_c
        share_ca = int(ca) / tot_c
        atk_h = round(max(0.95, min(1.06, 1.0 + 0.14 * (share_ch - 0.5))), 4)
        atk_a = round(max(0.95, min(1.06, 1.0 + 0.14 * (share_ca - 0.5))), 4)
        notes.append(f"角球{ch}-{ca}→攻势微调主{atk_h:.2f}/客{atk_a:.2f}")
    else:
        atk_h, atk_a = 1.0, 1.0

    sup_on_away = 1.0
    sup_on_home = 1.0

    sv_h, sv_a = espn_state.get("saves_home"), espn_state.get("saves_away")
    sh_h, sh_a = espn_state.get("shots_home"), espn_state.get("shots_away")

    if sv_h is not None and int(sv_h) >= 3:
        sv_h_i = int(sv_h)
        sh_a_i = int(sh_a) if sh_a is not None else 0
        sv_a_i = int(sv_a) if sv_a is not None else 0
        if sh_a_i >= 7 and sv_h_i >= 4:
            sup_on_away *= 0.97
            notes.append(f"主扑救{sv_h_i}/客射门{sh_a_i}（客攻势频密但主门将状态在线，微抑客λ）")
        elif sv_h_i >= 4 and (sv_h_i - sv_a_i) >= 2:
            sup_on_away *= 0.98
            notes.append(f"主扑救{sv_h_i}次占优（门将状态稳健，微抑客λ）")
        else:
            notes.append(f"主扑救{sv_h_i}/客射门{sh_a_i if sh_a is not None else '--'}")

    if sv_a is not None and int(sv_a) >= 3:
        sv_a_i = int(sv_a)
        sh_h_i = int(sh_h) if sh_h is not None else 0
        sv_h_i = int(sv_h) if sv_h is not None else 0
        if sh_h_i >= 7 and sv_a_i >= 4:
            sup_on_home *= 0.97
            notes.append(f"客扑救{sv_a_i}/主射门{sh_h_i}（主攻势频密但客门将状态在线，微抑主λ）")
        elif sv_a_i >= 4 and (sv_a_i - sv_h_i) >= 2:
            sup_on_home *= 0.98
            notes.append(f"客扑救{sv_a_i}次占优（门将状态稳健，微抑主λ）")
        else:
            notes.append(f"客扑救{sv_a_i}/主射门{sh_h_i if sh_h is not None else '--'}")

    def _def_work_score(side: str) -> int | None:
        vals = [
            espn_state.get(f"tackles_{side}"),
            espn_state.get(f"interceptions_{side}"),
            espn_state.get(f"clearances_{side}"),
        ]
        if all(v is None for v in vals):
            return None
        tkl = int(espn_state.get(f"tackles_{side}") or 0)
        itc = int(espn_state.get(f"interceptions_{side}") or 0)
        clr = int(espn_state.get(f"clearances_{side}") or 0)
        return tkl + itc + clr

    dw_h = _def_work_score("home")
    dw_a = _def_work_score("away")

    if dw_h is not None and dw_a is not None and (dw_h + dw_a) >= 8:
        diff_d = (dw_h - dw_a) / max(8, dw_h + dw_a)
        sup_on_away *= max(0.96, min(1.04, 1.0 - 0.06 * diff_d))
        sup_on_home *= max(0.96, min(1.04, 1.0 + 0.06 * diff_d))
        notes.append(f"断/截/围主{dw_h}/客{dw_a}")

    fh, fa = espn_state.get("fouls_home"), espn_state.get("fouls_away")
    if fh is not None and fa is not None:
        if int(fh) >= 10 and (int(fh) - int(fa)) >= 4:
            sup_on_home *= 1.03
            notes.append(f"主队犯规偏高({int(fh)}次)")
        if int(fa) >= 10 and (int(fa) - int(fh)) >= 4:
            sup_on_away *= 1.03
            notes.append(f"客队犯规偏高({int(fa)}次)")

    def_h = round(max(0.94, min(1.06, sup_on_home)), 4)
    def_a = round(max(0.94, min(1.06, sup_on_away)), 4)

    note_str = "；".join(notes) if notes else "攻防细项中性或暂缺(1.00)"
    return atk_h, atk_a, def_h, def_a, note_str


def compute_bench_fatigue_mods(
    minute: int,
    curr_h: int,
    curr_a: int,
    espn_state: dict,
    home_bench_boost: float,
    away_bench_boost: float,
) -> tuple[float, float, str]:
    """体能衰减与替补席生力军修正（限制在 0.94 ~ 1.15 之间）"""
    if minute < 55:
        return 1.0, 1.0, "上半场/中段体能均衡(1.00)"

    subs_h = int(espn_state.get("subs_home") or 0)
    subs_a = int(espn_state.get("subs_away") or 0)

    def side_factor(subs_used: int, bench_pot: float, goal_diff: int) -> float:
        if subs_used <= 0:
            return 0.96 if minute >= 65 else 0.99
        active_ratio = min(1.0, 0.55 + 0.22 * (subs_used - 1))
        boost = 1.0 + (bench_pot - 1.0) * active_ratio
        if goal_diff < 0:
            boost += 0.03
        elif goal_diff == 0:
            boost += 0.015
        return max(0.94, min(1.15, boost))

    fh = round(side_factor(subs_h, home_bench_boost, curr_h - curr_a), 4)
    fa = round(side_factor(subs_a, away_bench_boost, curr_a - curr_h), 4)
    note = (
        f"主已换{subs_h}人(板凳潜力{home_bench_boost:.2f}→倍率{fh:.2f})，"
        f"客已换{subs_a}人(板凳潜力{away_bench_boost:.2f}→倍率{fa:.2f})"
    )
    return fh, fa, note


def compute_inplay_dynamic_lambda_mods(
    minute: int,
    curr_h: int,
    curr_a: int,
    base_lam_h: float,
    base_lam_a: float,
) -> tuple[float, float, str]:
    """赛中动态贝叶斯强度修正（限制在 0.85 ~ 1.25 阻尼区间）"""
    elapsed_ratio = max(0.08, min(1.0, float(minute) / 95.0))
    exp_so_far_h = base_lam_h * elapsed_ratio
    exp_so_far_a = base_lam_a * elapsed_ratio

    surplus_h = curr_h - exp_so_far_h
    surplus_a = curr_a - exp_so_far_a

    mom_h = 1.0
    mom_a = 1.0
    notes = []

    if curr_h >= 2 and surplus_h > 0.4:
        mom_h += min(0.16, 0.08 * surplus_h)
        notes.append(f"主队超预期连进({curr_h}球)势头+{round((mom_h - 1.0) * 100)}%")
    if curr_a >= 2 and surplus_a > 0.4:
        mom_a += min(0.16, 0.08 * surplus_a)
        notes.append(f"客队超预期连进({curr_a}球)势头+{round((mom_a - 1.0) * 100)}%")

    strength_gap = base_lam_h - base_lam_a
    if strength_gap >= 0.45 and curr_h < curr_a:
        chase_boost = min(0.15, 0.08 + 0.05 * strength_gap)
        mom_h += chase_boost
        mom_a *= 0.93
        notes.append(f"强队(主)落后反扑+{round(chase_boost * 100)}%，弱队(客)领先回收")
    elif strength_gap <= -0.45 and curr_a < curr_h:
        chase_boost = min(0.15, 0.08 + 0.05 * abs(strength_gap))
        mom_a += chase_boost
        mom_h *= 0.93
        notes.append(f"强队(客)落后反扑+{round(chase_boost * 100)}%，弱队(主)领先回收")
    elif base_lam_h >= 1.35 and base_lam_a >= 1.35 and minute < 82:
        diff = curr_h - curr_a
        if diff in (-1, -2):
            b = 0.06 if diff == -1 else 0.10
            mom_h += b
            mom_a *= 0.96
            notes.append(f"强强对话主队落后{abs(diff)}球反扑+{round(b * 100)}%")
        elif diff in (1, 2):
            b = 0.06 if diff == 1 else 0.10
            mom_a += b
            mom_h *= 0.96
            notes.append(f"强强对话客队落后{diff}球反扑+{round(b * 100)}%")

    dyn_h = round(max(0.85, min(1.25, mom_h)), 4)
    dyn_a = round(max(0.85, min(1.25, mom_a)), 4)
    note_str = "；".join(notes) if notes else "动态势头中性(1.00)"
    return dyn_h, dyn_a, note_str


def validate_lambda_quality(lam_h: float, lam_a: float, is_live: bool, ai_h: float, ai_a: float, tot_mod: float) -> dict:
    checks = []
    passed = True

    if lam_h <= 0 or lam_a <= 0 or math.isnan(lam_h) or math.isnan(lam_a):
        passed = False
        checks.append("lambda_non_positive")

    upper_bound = 4.5 if not is_live else 5.0
    if lam_h > upper_bound or lam_a > upper_bound:
        checks.append("lambda_high_clamped")

    if abs(ai_h - 1.0) > 0.16 or abs(ai_a - 1.0) > 0.16 or abs(tot_mod - 1.0) > 0.14:
        checks.append("mod_bounded")

    return {
        "passed": passed,
        "lam_h": round(lam_h, 3),
        "lam_a": round(lam_a, 3),
        "lam_total": round(lam_h + lam_a, 3),
        "flags": checks if checks else ["ok"],
    }


def build_snapshot_narrative(
    stage_label: str,
    is_live: bool,
    minute: int,
    clock_label: str,
    curr_h: int,
    curr_a: int,
    home_team: str,
    away_team: str,
    home_prior: dict,
    away_prior: dict,
    ai_home_mod: float,
    ai_away_mod: float,
    total_mod: float,
    sot_mod_h: float,
    sot_mod_a: float,
    atk_mod_h: float,
    atk_mod_a: float,
    def_mod_h: float,
    def_mod_a: float,
    stat_def_note: str,
    dyn_mod_h: float,
    dyn_mod_a: float,
    dyn_note: str,
    bench_mod_h: float,
    bench_mod_a: float,
    bench_note: str,
    espn_state: dict,
    lam_h: float,
    lam_a: float,
    ai_summary: str,
) -> tuple[str, str]:
    recent_ev = espn_state.get("latest_event_text") or ""
    event_list = espn_state.get("recent_events_list") or []
    disp_time = clock_label or f"{minute}'"

    if "中场结束总分析" in stage_label:
        event_desc = f"上半场结束总结（{curr_h}-{curr_a}）" + (f" · 近况：{recent_ev}" if recent_ev else "")
    elif "下半场开球更新" in stage_label:
        event_desc = f"下半场开球衔接（{disp_time}，当前 {curr_h}-{curr_a}）"
    elif is_live:
        if "关键事件" in stage_label:
            event_desc = recent_ev or (event_list[-1] if event_list else f"比分/事件变动 ({curr_h}-{curr_a}, {disp_time})")
        elif "冲刺滚球" in stage_label:
            event_desc = f"末段滚球推进至 {disp_time}（当前 {curr_h}-{curr_a}）" + (f" · 近况：{recent_ev}" if recent_ev else "")
        else:
            event_desc = f"常规时间节点 {disp_time}（当前 {curr_h}-{curr_a}）"
    else:
        event_desc = stage_label

    parts = [
        f"底盘：贝叶斯攻防（{home_team} 攻{float(home_prior['attack_mean']):.2f}/守{float(home_prior['defense_mean']):.2f}，{away_team} 攻{float(away_prior['attack_mean']):.2f}/守{float(away_prior['defense_mean']):.2f}）"
        f"，赛前/首发修正主 {ai_home_mod:.2f} / 客 {ai_away_mod:.2f} / 节奏 {total_mod:.2f}。"
    ]

    if is_live or "中场结束总分析" in stage_label:
        rem_min = max(2.5, 95.0 - float(minute))
        parts.append(
            f"赛况：{disp_time}，当前 {curr_h}-{curr_a}，剩余时间系数 {rem_min/95.0:.2f}；"
            f"红牌主{espn_state.get('red_home', 0)}/客{espn_state.get('red_away', 0)}；"
            f"动态强度主 {dyn_mod_h:.2f}/客 {dyn_mod_a:.2f}（{dyn_note}）。"
        )
        parts.append(f"体能与替补：{bench_note}。")

        poss_h, poss_a = espn_state.get("poss_home"), espn_state.get("poss_away")
        shots_h, shots_a = espn_state.get("shots_home"), espn_state.get("shots_away")
        sot_h, sot_a = espn_state.get("sot_home"), espn_state.get("sot_away")
        ch, ca = espn_state.get("corners_home"), espn_state.get("corners_away")
        sv_h, sv_a = espn_state.get("saves_home"), espn_state.get("saves_away")
        fh, fa = espn_state.get("fouls_home"), espn_state.get("fouls_away")

        if sot_h is not None and sot_a is not None:
            poss_txt = f"控球 {poss_h}%-{poss_a}%，" if (poss_h is not None and poss_a is not None) else ""
            shots_txt = f"射门 {shots_h}-{shots_a}，" if (shots_h is not None and shots_a is not None) else ""
            cor_txt = f"角球 {ch}-{ca}，" if (ch is not None and ca is not None) else ""
            sv_txt = f"扑救 {sv_h}-{sv_a}，" if (sv_h is not None and sv_a is not None) else ""
            fl_txt = f"犯规 {fh}-{fa}，" if (fh is not None and fa is not None) else ""
            parts.append(
                f"技术统计：{poss_txt}{shots_txt}{cor_txt}{sv_txt}{fl_txt}射正 {sot_h}-{sot_a}；"
                f"射正倍率主 {sot_mod_h:.2f}/客 {sot_mod_a:.2f}，攻势倍率主 {atk_mod_h:.2f}/客 {atk_mod_a:.2f}，防压倍率主 {def_mod_h:.2f}/客 {def_mod_a:.2f}（{stat_def_note}）。"
            )
        else:
            parts.append("技术统计：ESPN 滚球统计暂缺或未齐，射正与攻防细项倍率按 1.00 处理。")

    parts.append(f"剩余/预期 λ：{home_team} {lam_h:.2f} vs {away_team} {lam_a:.2f}。")

    if ai_summary:
        parts.append(f"情报备注：{ai_summary}")

    return event_desc, " ".join(parts)


def compute_dfis_probabilities(
    home_prior: dict,
    away_prior: dict,
    ai_home_mod: float,
    ai_away_mod: float,
    total_mod: float,
    is_live: bool,
    minute: int,
    curr_h: int,
    curr_a: int,
    espn_state: dict,
    stage_label: str = "",
    home_team: str = "主队",
    away_team: str = "客队",
    ai_summary: str = "",
    home_bench_boost: float = 1.03,
    away_bench_boost: float = 1.03,
    clock_label: str = "",
) -> tuple[float, float, float, dict]:
    A_H = math.log(max(0.35, float(home_prior["attack_mean"])) / LEAGUE_AVG_GOALS)
    D_H = -math.log(max(0.35, float(home_prior["defense_mean"])) / LEAGUE_AVG_GOALS)
    A_A = math.log(max(0.35, float(away_prior["attack_mean"])) / LEAGUE_AVG_GOALS)
    D_A = -math.log(max(0.35, float(away_prior["defense_mean"])) / LEAGUE_AVG_GOALS)

    ln_lam_h = BETA_0 + A_H - D_A + BETA_H + math.log(max(0.5, ai_home_mod * total_mod))
    ln_lam_a = BETA_0 + A_A - D_H + math.log(max(0.5, ai_away_mod * total_mod))

    base_lam_h = math.exp(ln_lam_h)
    base_lam_a = math.exp(ln_lam_a)

    sot_mod_h, sot_mod_a = 1.0, 1.0
    atk_mod_h, atk_mod_a = 1.0, 1.0
    def_mod_h, def_mod_a = 1.0, 1.0
    stat_def_note = "赛前基准"
    dyn_mod_h, dyn_mod_a, dyn_note = 1.0, 1.0, "赛前基准"
    bench_mod_h, bench_mod_a, bench_note = 1.0, 1.0, "赛前基准"

    is_halftime_summary = ("中场结束总分析" in stage_label)

    if not is_live and not is_halftime_summary:
        lam_h = max(0.15, min(4.2, base_lam_h))
        lam_a = max(0.15, min(4.2, base_lam_a))
        base_h, base_a = 0, 0
    else:
        eff_min = 45 if is_halftime_summary else minute
        rem_minutes = max(2.5, 95.0 - float(eff_min))
        time_ratio = rem_minutes / 95.0

        red_h = espn_state.get("red_home", 0)
        red_a = espn_state.get("red_away", 0)
        red_factor_h = (0.76 ** red_h) * (1.18 ** red_a)
        red_factor_a = (0.76 ** red_a) * (1.18 ** red_h)

        late_boost_h, late_boost_a = 1.0, 1.0
        if eff_min >= 75:
            if curr_h < curr_a:
                late_boost_h = 1.15
            elif curr_a < curr_h:
                late_boost_a = 1.15
            else:
                late_boost_h = 1.06
                late_boost_a = 1.06

        sot_mod_h, sot_mod_a = compute_sot_dominance_mods(eff_min, espn_state)
        atk_mod_h, atk_mod_a, def_mod_h, def_mod_a, stat_def_note = compute_stats_and_defense_mods(eff_min, espn_state)
        dyn_mod_h, dyn_mod_a, dyn_note = compute_inplay_dynamic_lambda_mods(
            minute=eff_min,
            curr_h=curr_h,
            curr_a=curr_a,
            base_lam_h=base_lam_h,
            base_lam_a=base_lam_a,
        )
        bench_mod_h, bench_mod_a, bench_note = compute_bench_fatigue_mods(
            minute=eff_min,
            curr_h=curr_h,
            curr_a=curr_a,
            espn_state=espn_state,
            home_bench_boost=home_bench_boost,
            away_bench_boost=away_bench_boost,
        )

        lam_h = max(
            0.03,
            base_lam_h * time_ratio * red_factor_h * late_boost_h * sot_mod_h * atk_mod_h * def_mod_h * dyn_mod_h * bench_mod_h,
        )
        lam_a = max(
            0.03,
            base_lam_a * time_ratio * red_factor_a * late_boost_a * sot_mod_a * atk_mod_a * def_mod_a * dyn_mod_a * bench_mod_a,
        )
        base_h, base_a = curr_h, curr_a

    qa_meta = validate_lambda_quality(lam_h, lam_a, is_live or is_halftime_summary, ai_home_mod, ai_away_mod, total_mod)
    event_desc, rationale_desc = build_snapshot_narrative(
        stage_label=stage_label,
        is_live=is_live,
        minute=minute,
        clock_label=clock_label,
        curr_h=curr_h,
        curr_a=curr_a,
        home_team=home_team,
        away_team=away_team,
        home_prior=home_prior,
        away_prior=away_prior,
        ai_home_mod=ai_home_mod,
        ai_away_mod=ai_away_mod,
        total_mod=total_mod,
        sot_mod_h=sot_mod_h,
        sot_mod_a=sot_mod_a,
        atk_mod_h=atk_mod_h,
        atk_mod_a=atk_mod_a,
        def_mod_h=def_mod_h,
        def_mod_a=def_mod_a,
        stat_def_note=stat_def_note,
        dyn_mod_h=dyn_mod_h,
        dyn_mod_a=dyn_mod_a,
        dyn_note=dyn_note,
        bench_mod_h=bench_mod_h,
        bench_mod_a=bench_mod_a,
        bench_note=bench_note,
        espn_state=espn_state,
        lam_h=lam_h,
        lam_a=lam_a,
        ai_summary=ai_summary,
    )
    qa_meta["event_desc"] = event_desc
    qa_meta["rationale_desc"] = rationale_desc
    qa_meta["clock_label"] = clock_label or (f"{minute}'" if minute > 0 else "赛前")
    qa_meta["home_bench_boost"] = home_bench_boost
    qa_meta["away_bench_boost"] = away_bench_boost

    if is_live or is_halftime_summary:
        qa_meta["dyn_mod_h"] = dyn_mod_h
        qa_meta["dyn_mod_a"] = dyn_mod_a
        qa_meta["bench_mod_h"] = bench_mod_h
        qa_meta["bench_mod_a"] = bench_mod_a
        qa_meta["sot_mod_h"] = sot_mod_h
        qa_meta["sot_mod_a"] = sot_mod_a
        qa_meta["atk_mod_h"] = atk_mod_h
        qa_meta["atk_mod_a"] = atk_mod_a
        qa_meta["def_mod_h"] = def_mod_h
        qa_meta["def_mod_a"] = def_mod_a
        qa_meta["poss_h"] = espn_state.get("poss_home")
        qa_meta["poss_a"] = espn_state.get("poss_away")
        qa_meta["shots_h"] = espn_state.get("shots_home")
        qa_meta["shots_a"] = espn_state.get("shots_away")
        qa_meta["sot_h"] = espn_state.get("sot_home")
        qa_meta["sot_a"] = espn_state.get("sot_away")
        qa_meta["corners_h"] = espn_state.get("corners_home")
        qa_meta["corners_a"] = espn_state.get("corners_away")
        qa_meta["saves_h"] = espn_state.get("saves_home")
        qa_meta["saves_a"] = espn_state.get("saves_away")
        qa_meta["fouls_h"] = espn_state.get("fouls_home")
        qa_meta["fouls_a"] = espn_state.get("fouls_away")

    raw_matrix = {}
    total_mass = 0.0
    for dx in range(8):
        px = poisson_pmf(dx, lam_h)
        for dy in range(8):
            py = poisson_pmf(dy, lam_a)
            tau = dixon_coles_tau(dx, dy, lam_h, lam_a) if (not is_live and not is_halftime_summary) else 1.0
            p = px * py * tau
            raw_matrix[(base_h + dx, base_a + dy)] = p
            total_mass += p

    prob_h, prob_d, prob_a = 0.0, 0.0, 0.0
    score_probs = {}
    for (fh, fa), p in raw_matrix.items():
        norm_p = p / total_mass
        if fh > fa:
            prob_h += norm_p
        elif fh == fa:
            prob_d += norm_p
        else:
            prob_a += norm_p
        if fh <= 5 and fa <= 5:
            score_probs[f"{fh}-{fa}"] = round(norm_p, 6)

    top_scores = dict(sorted(score_probs.items(), key=lambda x: x[1], reverse=True)[:12])
    top_scores["_dfis_meta"] = qa_meta
    return round(prob_h, 4), round(prob_d, 4), round(prob_a, 4), top_scores


# =========================================================================
# 6. ESPN 时钟/补时解析、关键事件、官方首发与 boxscore 统计提取
# =========================================================================
def parse_match_clock(display_clock: str, period: int, status: str = "IN_PLAY") -> tuple[int, str]:
    raw = str(display_clock or "").strip()
    if status == "PAUSED":
        return 45, "中场休息"

    nums = [int(x) for x in re.findall(r"\d+", raw)]
    if not nums:
        if period == 2:
            return 45, "45'"
        return 0, raw or "0'"

    base_m = nums[0]
    add_m = nums[1] if len(nums) > 1 else 0
    total_m = base_m + add_m

    if period == 1 and (add_m > 0 or base_m > 45):
        stoppage = add_m if add_m > 0 else (base_m - 45)
        calc_min = 45 + max(1, stoppage)
        return calc_min, f"45+{max(1, stoppage)}' (上半场补时)"

    if period in (2, 0) and (add_m > 0 or (90 < base_m <= 105)):
        stoppage = add_m if add_m > 0 else (base_m - 90)
        calc_min = 90 + max(1, stoppage)
        return calc_min, f"90+{max(1, stoppage)}' (下半场补时)"

    label = raw if raw.endswith("'") else f"{total_m}'"
    return total_m, label


def _parse_stat_float(val_str) -> float | None:
    if val_str is None:
        return None
    s = str(val_str).replace("%", "").strip()
    if not s or s == "-":
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None


def _extract_boxscore_stats(data: dict, home_id: str, away_id: str) -> dict:
    out = {
        "poss_home": None,
        "poss_away": None,
        "shots_home": None,
        "shots_away": None,
        "sot_home": None,
        "sot_away": None,
        "corners_home": None,
        "corners_away": None,
        "fouls_home": None,
        "fouls_away": None,
        "saves_home": None,
        "saves_away": None,
        "tackles_home": None,
        "tackles_away": None,
        "interceptions_home": None,
        "interceptions_away": None,
        "clearances_home": None,
        "clearances_away": None,
    }
    box_teams = data.get("boxscore", {}).get("teams", [])
    for idx, bt in enumerate(box_teams):
        ha = bt.get("homeAway", "")
        tid = str(bt.get("team", {}).get("id", ""))
        if ha == "home" or (home_id and tid == home_id) or (not ha and not tid and idx == 0):
            side = "home"
        elif ha == "away" or (away_id and tid == away_id) or (not ha and not tid and idx == 1):
            side = "away"
        else:
            continue

        for st in bt.get("statistics", []):
            key_blob = " ".join([
                str(st.get("name") or ""),
                str(st.get("abbreviation") or ""),
                str(st.get("label") or ""),
            ]).lower()
            raw_val = st.get("displayValue") if st.get("displayValue") is not None else st.get("value")
            num = _parse_stat_float(raw_val)
            if num is None:
                continue

            if "possession" in key_blob or key_blob.strip() == "poss":
                out[f"poss_{side}"] = round(num, 1)
            elif "on target" in key_blob or "shots on goal" in key_blob or key_blob.strip() in ("sog", "sot"):
                out[f"sot_{side}"] = int(round(num))
            elif "total shots" in key_blob or "shots" in key_blob or key_blob.strip() == "sh":
                if out[f"shots_{side}"] is None:
                    out[f"shots_{side}"] = int(round(num))
            elif "corner" in key_blob or key_blob.strip() in ("ck", "cor"):
                out[f"corners_{side}"] = int(round(num))
            elif "foul" in key_blob or key_blob.strip() == "fc":
                out[f"fouls_{side}"] = int(round(num))
            elif "save" in key_blob or key_blob.strip() == "sv":
                out[f"saves_{side}"] = int(round(num))
            elif "tackle" in key_blob or key_blob.strip() == "tkl":
                out[f"tackles_{side}"] = int(round(num))
            elif "intercept" in key_blob or key_blob.strip() == "int":
                out[f"interceptions_{side}"] = int(round(num))
            elif "clear" in key_blob or key_blob.strip() == "clr":
                out[f"clearances_{side}"] = int(round(num))

    return out


def fetch_espn_event_summary(league_slug: str, event_id: str, minutes_to_kickoff: float = 0.0, home_team: str = "主队", away_team: str = "客队") -> dict:
    try:
        data = espn_get(f"/apis/site/v2/sports/soccer/{league_slug}/summary?event={event_id}", timeout=8)

        comp = data.get("header", {}).get("competitions", [{}])[0]
        home_id, away_id = "", ""
        for c in comp.get("competitors", []):
            if c.get("homeAway") == "home":
                home_id = str(c.get("id", ""))
            elif c.get("homeAway") == "away":
                away_id = str(c.get("id", ""))

        home_starters, away_starters = [], []
        home_subs, away_subs = [], []

        for r in data.get("rosters", []):
            ha = r.get("homeAway", "")
            tid = str(r.get("team", {}).get("id", ""))
            is_home = (ha == "home") or (home_id and tid == home_id)
            roster_list = r.get("roster", [])

            starters_raw = [p for p in roster_list if p.get("starter") is True]
            subs_raw = [p for p in roster_list if p.get("starter") is False]

            if len(starters_raw) < 11 and len(roster_list) >= 11 and minutes_to_kickoff <= 75:
                starters_raw = roster_list[:11]
                subs_raw = roster_list[11:]

            def fmt_players(plist: list, limit: int) -> list[str]:
                out = []
                for p in plist[:limit]:
                    athlete = p.get("athlete", {})
                    name = athlete.get("displayName") or athlete.get("shortName") or ""
                    pos = p.get("position", {}).get("abbreviation", "")
                    if name:
                        out.append(f"{name}({pos})" if pos else name)
                return out

            if is_home:
                home_starters = fmt_players(starters_raw, 11)
                home_subs = fmt_players(subs_raw, 7)
            else:
                away_starters = fmt_players(starters_raw, 11)
                away_subs = fmt_players(subs_raw, 7)

        lineup_ready = len(home_starters) >= 11 and len(away_starters) >= 11

        key_events = []
        recent_events_list = []
        red_h, red_a = 0, 0
        subs_h, subs_a = 0, 0

        for ev in data.get("keyEvents", []):
            ev_type_raw = ev.get("type", {}).get("text") or ""
            ev_type = ev_type_raw.lower()
            tid = str(ev.get("team", {}).get("id", ""))
            side_label = home_team if tid == home_id else (away_team if tid == away_id else "")
            clk = str(ev.get("clock", {}).get("displayValue") or "").strip()
            ev_text = str(ev.get("text") or ev.get("shortText") or "").strip()

            player_name = ""
            parts_list = ev.get("participants") or []
            if parts_list and isinstance(parts_list, list):
                ath = parts_list[0].get("athlete") or {}
                player_name = str(ath.get("shortName") or ath.get("displayName") or "").strip()

            if "red card" in ev_type:
                if tid == home_id:
                    red_h += 1
                elif tid == away_id:
                    red_a += 1

            if "substitution" in ev_type:
                if tid == home_id:
                    subs_h += 1
                elif tid == away_id:
                    subs_a += 1

            if any(k in ev_type for k in ["goal", "red card", "yellow card", "substitution"]):
                ev_id = str(ev.get("id") or f"{ev_type}_{clk}_{player_name}")
                key_events.append(ev_id)

                if "goal" in ev_type and "own" not in ev_type:
                    kind_cn = "进球"
                elif "own" in ev_type and "goal" in ev_type:
                    kind_cn = "乌龙球"
                elif "red card" in ev_type:
                    kind_cn = "红牌"
                elif "yellow card" in ev_type:
                    kind_cn = "黄牌"
                else:
                    kind_cn = "换人"

                who_part = f"{side_label} {player_name}".strip() if (side_label or player_name) else ev_text[:28]
                time_part = f" {clk}" if clk else ""
                recent_events_list.append(f"{kind_cn}：{who_part}{time_part}".strip())

        box_stats = _extract_boxscore_stats(data, home_id, away_id)

        return {
            "lineup_ready": lineup_ready,
            "home_starters": home_starters,
            "away_starters": away_starters,
            "home_subs": home_subs,
            "away_subs": away_subs,
            "red_home": red_h,
            "red_away": red_a,
            "subs_home": subs_h,
            "subs_away": subs_a,
            "events_sig": ",".join(sorted(key_events)),
            "recent_events_list": recent_events_list[-4:],
            "latest_event_text": recent_events_list[-1] if recent_events_list else "",
            **box_stats,
        }
    except Exception:
        return {
            "lineup_ready": False,
            "home_starters": [],
            "away_starters": [],
            "home_subs": [],
            "away_subs": [],
            "red_home": 0,
            "red_away": 0,
            "subs_home": 0,
            "subs_away": 0,
            "events_sig": "",
            "recent_events_list": [],
            "latest_event_text": "",
            "poss_home": None,
            "poss_away": None,
            "shots_home": None,
            "shots_away": None,
            "sot_home": None,
            "sot_away": None,
            "corners_home": None,
            "corners_away": None,
            "fouls_home": None,
            "fouls_away": None,
            "saves_home": None,
            "saves_away": None,
            "tackles_home": None,
            "tackles_away": None,
            "interceptions_home": None,
            "interceptions_away": None,
            "clearances_home": None,
            "clearances_away": None,
        }


def get_latest_bench_boosts(match_id: str) -> tuple[float, float]:
    try:
        res = (
            supabase.table("prediction_snapshots")
            .select("top_scores")
            .eq("match_id", match_id)
            .order("created_at", desc=True)
            .limit(1)
            .execute()
        )
        if res.data:
            meta = (res.data[0].get("top_scores") or {}).get("_dfis_meta") or {}
            hb = float(meta.get("home_bench_boost") or 1.03)
            ab = float(meta.get("away_bench_boost") or 1.03)
            return hb, ab
    except Exception:
        pass
    return 1.03, 1.03


def check_five_tier_trigger(
    match_row: dict,
    status: str,
    minute: int,
    clock_label: str,
    score_sig: str,
    espn_state: dict,
) -> tuple[bool, str, dict]:
    now = datetime.now(timezone.utc)
    updates = {}

    if status == "FINISHED":
        return False, "", updates

    prev_status = match_row.get("status") or ""
    prev_hash = match_row.get("last_event_hash") or ""

    if status == "PAUSED":
        if prev_status != "PAUSED" and "HT_SUMMARY" not in prev_hash:
            curr_hash = f"{score_sig}|{espn_state.get('events_sig', '')}|HT_SUMMARY"
            updates["last_event_hash"] = curr_hash
            updates["last_pred_at"] = now.isoformat()
            return True, "中场结束总分析", updates
        return False, "", updates

    if status in ("IN_PLAY", "LIVE"):
        curr_hash = f"{score_sig}|{espn_state.get('events_sig', '')}"
        prev_bucket = match_row.get("last_minute_bucket")
        if prev_bucket is None:
            prev_bucket = -1

        curr_bucket = (minute // 15) if minute < 75 else minute

        if curr_hash != prev_hash:
            updates["last_event_hash"] = curr_hash
            updates["last_minute_bucket"] = max(prev_bucket, curr_bucket)
            updates["last_pred_at"] = now.isoformat()
            return True, f"关键事件 ({clock_label or str(minute) + chr(39)})", updates

        second_half_restart = (
            (prev_status == "PAUSED" and minute >= 45)
            or (45 <= minute <= 52 and prev_bucket < 3)
        )
        if second_half_restart:
            updates["last_minute_bucket"] = max(prev_bucket, 3)
            updates["last_pred_at"] = now.isoformat()
            return True, f"下半场开球更新 ({clock_label or str(minute) + chr(39)})", updates

        if curr_bucket > prev_bucket:
            updates["last_minute_bucket"] = curr_bucket
            updates["last_pred_at"] = now.isoformat()
            label = f"冲刺滚球 ({clock_label or str(minute) + chr(39)})" if minute >= 75 else f"{(minute // 15) * 15}分钟节点"
            return True, label, updates

        return False, "", updates

    if espn_state.get("lineup_ready") and not match_row.get("lineup_confirmed"):
        updates["lineup_confirmed"] = True
        updates["last_pred_at"] = now.isoformat()
        return True, "官方首发已出", updates

    last_pred_raw = match_row.get("last_pred_at")
    if not last_pred_raw:
        updates["last_pred_at"] = now.isoformat()
        return True, "赛前基准预测", updates

    try:
        last_pred_dt = datetime.fromisoformat(last_pred_raw.replace("Z", "+00:00"))
        if now - last_pred_dt >= timedelta(hours=6):
            updates["last_pred_at"] = now.isoformat()
            return True, "赛前6小时更新", updates
    except Exception:
        updates["last_pred_at"] = now.isoformat()
        return True, "赛前基准预测", updates

    return False, "", updates


# =========================================================================
# 7. 主巡检接口（Cron-job 每分钟访问一次）
# =========================================================================
@app.get("/")
def health_check():
    return {
        "service": "DFIS BayesPoisson Engine v1.0",
        "status": "running",
        "gemini_model": GEMINI_MODEL,
        "google_search_enabled": ENABLE_GOOGLE_SEARCH,
        "aliases_loaded": len(TEAM_ALIASES),
    }


@app.get("/tick")
def run_tick():
    now = datetime.now(timezone.utc)
    window_start = now - timedelta(hours=36)
    window_end = now + timedelta(days=4)
    months_to_fetch = {window_start.strftime("%Y%m"), window_end.strftime("%Y%m")}

    matches_scanned = 0
    triggered_events = []
    errors = []
    gemini_calls_this_tick = 0
    max_gemini_calls = 6 if ENABLE_GOOGLE_SEARCH else 10

    db_res = supabase.table("matches_history").select("*").order("match_date", desc=True).limit(250).execute()
    db_matches = {row["match_id"]: row for row in (db_res.data or [])}

    for slug, league_name in LEAGUES.items():
        events = []
        for ym in sorted(months_to_fetch):
            try:
                sb_data = espn_get(f"/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={ym}&limit=200", timeout=10)
                events.extend(sb_data.get("events", []))
            except Exception as e:
                errors.append(f"{slug}({ym}): {str(e)[:80]}")

        for ev in events:
            match_date_str = ev.get("date", "")
            try:
                match_dt = datetime.fromisoformat(match_date_str.replace("Z", "+00:00"))
            except Exception:
                continue

            if not (window_start <= match_dt <= window_end):
                continue

            matches_scanned += 1
            event_id = str(ev.get("id", ""))
            match_id = f"espn_{event_id}"
            comp = ev.get("competitions", [{}])[0]
            competitors = comp.get("competitors", [])
            if len(competitors) < 2:
                continue

            home_c = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
            away_c = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])

            home_team = normalize_team_name(home_c.get("team", {}).get("displayName", "Home"))
            away_team = normalize_team_name(away_c.get("team", {}).get("displayName", "Away"))
            home_score = int(home_c.get("score") or 0)
            away_score = int(away_c.get("score") or 0)

            status_obj = comp.get("status", {})
            state_type = status_obj.get("type", {}).get("state", "pre")
            detail_txt = str(status_obj.get("type", {}).get("detail") or "").lower()
            is_halftime_flag = bool(status_obj.get("type", {}).get("completed") is False and ("halftime" in detail_txt or "half-time" in detail_txt))

            if state_type == "in":
                status = "PAUSED" if is_halftime_flag else "IN_PLAY"
            elif state_type == "post":
                status = "FINISHED"
            else:
                status = "SCHEDULED"

            period = int(status_obj.get("period", 1) or 1)
            minute, clock_label = parse_match_clock(status_obj.get("displayClock", ""), period, status)
            existing_row = db_matches.get(match_id)
            cached_hb, cached_ab = 1.03, 1.03

            if not existing_row and status == "FINISHED":
                existing_row = {
                    "match_id": match_id,
                    "league": league_name,
                    "match_date": match_date_str,
                    "home_team": home_team,
                    "away_team": away_team,
                    "home_score": home_score,
                    "away_score": away_score,
                    "status": "FINISHED",
                    "ai_home_mod": 1.0,
                    "ai_away_mod": 1.0,
                    "total_goals_mod": 1.0,
                    "ai_summary": "已完赛赛果入库",
                    "bayesian_updated": False,
                    "last_pred_at": None,
                    "lineup_confirmed": False,
                    "last_event_hash": "",
                    "last_minute_bucket": -1,
                }
                supabase.table("matches_history").upsert(existing_row).execute()

            need_ai_enrich = (status != "FINISHED") and (not existing_row or not existing_row.get("ai_summary"))
            if need_ai_enrich and gemini_calls_this_tick < max_gemini_calls:
                home_prior_tmp = get_or_init_team_prior(home_team, league_name)
                venue_city = comp.get("venue", {}).get("address", {}).get("city", "")
                weather_mod, weather_tag = fetch_match_weather(home_prior_tmp, venue_city, match_dt)

                ai_res = analyze_prematch_with_gemini(
                    home_team, away_team, league_name, match_date_str, weather_tag
                )
                gemini_calls_this_tick += 1
                ai_h, ai_a, ai_tot, ai_sum = ai_res["home_mod"], ai_res["away_mod"], ai_res["total_mod"], ai_res["summary"]
                cached_hb, cached_ab = ai_res["home_bench_boost"], ai_res["away_bench_boost"]
                combined_total_mod = round(weather_mod * ai_tot, 3)

                if not existing_row:
                    existing_row = {
                        "match_id": match_id,
                        "league": league_name,
                        "match_date": match_date_str,
                        "home_team": home_team,
                        "away_team": away_team,
                        "home_score": home_score if status in ("IN_PLAY", "PAUSED") else None,
                        "away_score": away_score if status in ("IN_PLAY", "PAUSED") else None,
                        "status": status,
                        "ai_home_mod": ai_h,
                        "ai_away_mod": ai_a,
                        "total_goals_mod": combined_total_mod,
                        "ai_summary": ai_sum,
                        "bayesian_updated": False,
                        "last_pred_at": None,
                        "lineup_confirmed": False,
                        "last_event_hash": "",
                        "last_minute_bucket": -1,
                    }
                    supabase.table("matches_history").upsert(existing_row).execute()
                else:
                    existing_row["ai_home_mod"] = ai_h
                    existing_row["ai_away_mod"] = ai_a
                    existing_row["total_goals_mod"] = combined_total_mod
                    existing_row["ai_summary"] = ai_sum
                    supabase.table("matches_history").update({
                        "ai_home_mod": ai_h,
                        "ai_away_mod": ai_a,
                        "total_goals_mod": combined_total_mod,
                        "ai_summary": ai_sum,
                    }).eq("match_id", match_id).execute()

            if not existing_row:
                continue

            if status == "FINISHED":
                if not existing_row.get("bayesian_updated"):
                    update_bayesian_after_match(match_id, home_team, away_team, home_score, away_score, league_name)
                    supabase.table("matches_history").update({
                        "status": "FINISHED",
                        "home_score": home_score,
                        "away_score": away_score,
                        "bayesian_updated": True,
                    }).eq("match_id", match_id).execute()
                    triggered_events.append(f"{home_team} vs {away_team} [完赛贝叶斯更新 {home_score}-{away_score}]")
                continue

            minutes_to_kickoff = (match_dt - now).total_seconds() / 60.0
            need_summary = (status in ("IN_PLAY", "PAUSED")) or (-15 <= minutes_to_kickoff <= 105 and not existing_row.get("lineup_confirmed"))
            espn_state = (
                fetch_espn_event_summary(slug, event_id, minutes_to_kickoff, home_team, away_team)
                if need_summary
                else {}
            )

            score_sig = f"{home_score}-{away_score}"
            should_run, stage_label, state_updates = check_five_tier_trigger(
                existing_row, status, minute, clock_label, score_sig, espn_state
            )

            base_update = {
                "status": status,
                "home_score": home_score if status in ("IN_PLAY", "PAUSED") else None,
                "away_score": away_score if status in ("IN_PLAY", "PAUSED") else None,
            }

            if not should_run:
                if existing_row.get("status") != status:
                    supabase.table("matches_history").update(base_update).eq("match_id", match_id).execute()
                continue

            home_prior = get_or_init_team_prior(home_team, league_name)
            away_prior = get_or_init_team_prior(away_team, league_name)
            hb, ab = get_latest_bench_boosts(match_id)
            if cached_hb != 1.03 or cached_ab != 1.03:
                hb, ab = cached_hb, cached_ab

            if stage_label == "官方首发已出" and gemini_calls_this_tick < max_gemini_calls + 2:
                venue_city = comp.get("venue", {}).get("address", {}).get("city", "")
                weather_mod, weather_tag = fetch_match_weather(home_prior, venue_city, match_dt)
                ai_res = analyze_lineup_with_gemini(
                    home_team=home_team,
                    away_team=away_team,
                    league=league_name,
                    home_starters=espn_state.get("home_starters", []),
                    away_starters=espn_state.get("away_starters", []),
                    home_subs=espn_state.get("home_subs", []),
                    away_subs=espn_state.get("away_subs", []),
                    weather_tag=weather_tag,
                )
                gemini_calls_this_tick += 1
                ai_h, ai_a, ai_tot, ai_sum = ai_res["home_mod"], ai_res["away_mod"], ai_res["total_mod"], ai_res["summary"]
                hb, ab = ai_res["home_bench_boost"], ai_res["away_bench_boost"]
                combined_total_mod = round(weather_mod * ai_tot, 3)

                existing_row["ai_home_mod"] = ai_h
                existing_row["ai_away_mod"] = ai_a
                existing_row["total_goals_mod"] = combined_total_mod
                existing_row["ai_summary"] = ai_sum

                base_update["ai_home_mod"] = ai_h
                base_update["ai_away_mod"] = ai_a
                base_update["total_goals_mod"] = combined_total_mod
                base_update["ai_summary"] = ai_sum

            elif stage_label == "赛前6小时更新" and gemini_calls_this_tick < max_gemini_calls + 2:
                venue_city = comp.get("venue", {}).get("address", {}).get("city", "")
                weather_mod, weather_tag = fetch_match_weather(home_prior, venue_city, match_dt)
                ai_res = analyze_prematch_with_gemini(
                    home_team, away_team, league_name, match_date_str, weather_tag
                )
                gemini_calls_this_tick += 1
                ai_h, ai_a, ai_tot, ai_sum = ai_res["home_mod"], ai_res["away_mod"], ai_res["total_mod"], ai_res["summary"]
                hb, ab = ai_res["home_bench_boost"], ai_res["away_bench_boost"]
                combined_total_mod = round(weather_mod * ai_tot, 3)

                existing_row["ai_home_mod"] = ai_h
                existing_row["ai_away_mod"] = ai_a
                existing_row["total_goals_mod"] = combined_total_mod
                existing_row["ai_summary"] = ai_sum

                base_update["ai_home_mod"] = ai_h
                base_update["ai_away_mod"] = ai_a
                base_update["total_goals_mod"] = combined_total_mod
                base_update["ai_summary"] = ai_sum

            cur_summary = str(existing_row.get("ai_summary") or "")
            prob_h, prob_d, prob_a, top_scores = compute_dfis_probabilities(
                home_prior=home_prior,
                away_prior=away_prior,
                ai_home_mod=float(existing_row.get("ai_home_mod") or 1.0),
                ai_away_mod=float(existing_row.get("ai_away_mod") or 1.0),
                total_mod=float(existing_row.get("total_goals_mod") or 1.0),
                is_live=(status == "IN_PLAY"),
                minute=minute,
                curr_h=home_score,
                curr_a=away_score,
                espn_state=espn_state,
                stage_label=stage_label,
                home_team=home_team,
                away_team=away_team,
                ai_summary=cur_summary,
                home_bench_boost=hb,
                away_bench_boost=ab,
                clock_label=clock_label,
            )

            supabase.table("prediction_snapshots").insert({
                "match_id": match_id,
                "stage_label": stage_label,
                "minute": minute if status in ("IN_PLAY", "PAUSED") else 0,
                "prob_home": prob_h,
                "prob_draw": prob_d,
                "prob_away": prob_a,
                "top_scores": top_scores,
            }).execute()

            base_update.update(state_updates)
            supabase.table("matches_history").update(base_update).eq("match_id", match_id).execute()
            triggered_events.append(f"{home_team} vs {away_team} [{stage_label}]")

    return {
        "status": "ok",
        "time": now.isoformat(),
        "matches_scanned": matches_scanned,
        "triggered_count": len(triggered_events),
        "events": triggered_events,
        "errors": errors,
    }
