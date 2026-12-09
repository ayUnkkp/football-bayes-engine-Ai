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
# 1. 环境变量安全读取
# =========================================================================
SUPABASE_URL = os.environ.get("SUPABASE_URL", "").strip().strip('"').strip("'").rstrip("/")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "").strip().strip('"').strip("'")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip().strip('"').strip("'")

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/json",
}

LEAGUES = {
    "uefa.champions": "Champions League",
    "eng.1": "Premier League",
    "esp.1": "La Liga",
    "ita.1": "Serie A",
    "ger.1": "Bundesliga",
    "fra.1": "Ligue 1",
}

TEAM_ALIASES = {
    "Manchester City": "Man City",
    "Manchester United": "Man United",
    "Nottingham Forest": "Nott'm Forest",
    "Newcastle United": "Newcastle",
    "Wolverhampton Wanderers": "Wolves",
    "Tottenham Hotspur": "Tottenham",
    "West Ham United": "West Ham",
    "Brighton & Hove Albion": "Brighton",
    "Leicester City": "Leicester",
    "Ipswich Town": "Ipswich",
    "Atlético Madrid": "Ath Madrid",
    "Athletic Club": "Ath Bilbao",
    "Real Sociedad": "Sociedad",
    "Real Betis": "Betis",
    "Celta Vigo": "Celta",
    "Deportivo Alavés": "Alaves",
    "Rayo Vallecano": "Vallecano",
    "Internazionale": "Inter",
    "AC Milan": "Milan",
    "Hellas Verona": "Verona",
    "AS Roma": "Roma",
    "Como 1907": "Como",
    "Paris Saint-Germain": "Paris SG",
    "Saint-Étienne": "St Etienne",
    "Olympique Lyonnais": "Lyon",
    "Olympique de Marseille": "Marseille",
    "AS Monaco": "Monaco",
    "Stade Brestois 29": "Brest",
    "Stade Rennais": "Rennes",
    "RC Lens": "Lens",
    "Bayern Munich": "Bayern Munich",
    "Bayer Leverkusen": "Leverkusen",
    "Borussia Dortmund": "Dortmund",
    "Borussia Mönchengladbach": "M'gladbach",
    "Eintracht Frankfurt": "Ein Frankfurt",
    "VfB Stuttgart": "Stuttgart",
    "SC Freiburg": "Freiburg",
    "1. FC Union Berlin": "Union Berlin",
    "1. FSV Mainz 05": "Mainz",
    "FC Augsburg": "Augsburg",
    "VfL Wolfsburg": "Wolvesburg",
    "SV Werder Bremen": "Werder Bremen",
    "1. FC Heidenheim 1846": "Heidenheim",
    "FC St. Pauli": "St Pauli",
}

STADIUM_COORDS = {
    "Arsenal": (51.55, -0.11), "Chelsea": (51.48, -0.19), "Tottenham": (51.60, -0.07),
    "West Ham": (51.54, -0.02), "Liverpool": (53.43, -2.96), "Everton": (53.44, -2.97),
    "Man City": (53.48, -2.20), "Man United": (53.46, -2.29), "Newcastle": (54.98, -1.62),
    "Aston Villa": (52.51, -1.88), "Brighton": (50.86, -0.08), "Real Madrid": (40.45, -3.69),
    "Ath Madrid": (40.44, -3.60), "Barcelona": (41.38, 2.12), "Girona": (41.96, 2.83),
    "Ath Bilbao": (43.26, -2.95), "Sociedad": (43.30, -1.97), "Betis": (37.36, -5.98),
    "Sevilla": (37.38, -5.97), "Inter": (45.48, 9.12), "Milan": (45.48, 9.12),
    "Juventus": (45.11, 7.64), "Atalanta": (45.71, 9.68), "Bologna": (44.49, 11.31),
    "Napoli": (40.83, 14.19), "Roma": (41.93, 12.45), "Lazio": (41.93, 12.45),
    "Bayern Munich": (48.22, 11.62), "Dortmund": (51.49, 7.45), "Leverkusen": (51.04, 7.00),
    "RB Leipzig": (51.35, 12.35), "Stuttgart": (48.79, 9.23), "Ein Frankfurt": (50.07, 8.65),
    "Paris SG": (48.84, 2.25), "Monaco": (43.73, 7.42), "Lille": (50.61, 3.13),
    "Brest": (48.40, -4.46), "Marseille": (43.27, 5.40), "Lyon": (45.77, 4.98),
    "Lens": (50.43, 2.81), "PSV Eindhoven": (51.44, 5.47), "Slovan Bratislava": (48.16, 17.14),
    "LASK": (48.29, 14.28), "Benfica": (38.75, -9.18), "Sporting CP": (38.76, -9.16),
}

LEAGUE_AVG_GOALS = 1.35
BETA_0 = math.log(LEAGUE_AVG_GOALS)
BETA_H = math.log(1.12)
DIXON_COLES_RHO = -0.11


def normalize_team_name(raw_name: str) -> str:
    return TEAM_ALIASES.get(raw_name, raw_name)


# =========================================================================
# 2. 免费实时天气接口（Open-Meteo）
# =========================================================================
def fetch_match_weather(home_team: str, match_dt: datetime) -> tuple[float, str]:
    coords = STADIUM_COORDS.get(home_team)
    if not coords:
        return 1.0, ""

    lat, lon = coords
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
            return 1.0, ""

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
        return 1.0, ""


# =========================================================================
# 3. Gemini 2.5 Flash 全维度情报评估
# =========================================================================
def analyze_prematch_with_gemini(
    home_team: str, away_team: str, league: str, match_date: str, weather_tag: str
) -> tuple[float, float, float, str]:
    if not GEMINI_API_KEY:
        return 1.0, 1.0, 1.0, f"【{weather_tag}】模型基准评估" if weather_tag else "模型基准评估"

    prompt = (
        f"你是一名资深足球量化分析师。请分析：{league}，{home_team}（主）vs {away_team}（客），开球时间 {match_date}，比赛地天气：{weather_tag or '正常'}。\n"
        f"请综合评估：1.核心球员伤缺；2.累计黄牌停赛风险与赛程轮换；3.替补席深度；4.赛前新闻与战术风格克制；5.天气对总进球影响。\n"
        f"输出带阻尼保护的修正倍率：\n"
        f"- home_mod: 主队进攻修正（严格限制在 0.86 到 1.14 之间，正常为 1.0）\n"
        f"- away_mod: 客队进攻修正（严格限制在 0.86 到 1.14 之间，正常为 1.0）\n"
        f"- total_mod: 比赛总进球节奏修正（严格限制在 0.88 到 1.10 之间，正常为 1.0）\n"
        f"- summary: 85字以内中文精炼情报摘要。\n"
        f'严格返回 JSON：{{"home_mod": 1.0, "away_mod": 1.0, "total_mod": 1.0, "summary": "..."}}'
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
    }

    try:
        resp = requests.post(url, json=payload, timeout=12)
        resp.raise_for_status()
        text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(text)
        h_mod = max(0.86, min(1.14, float(parsed.get("home_mod", 1.0))))
        a_mod = max(0.86, min(1.14, float(parsed.get("away_mod", 1.0))))
        t_mod = max(0.88, min(1.10, float(parsed.get("total_mod", 1.0))))
        raw_sum = str(parsed.get("summary", ""))[:200]
        full_sum = f"【{weather_tag}】{raw_sum}" if weather_tag else raw_sum
        return round(h_mod, 3), round(a_mod, 3), round(t_mod, 3), full_sum
    except Exception:
        return 1.0, 1.0, 1.0, f"【{weather_tag}】模型基准评估" if weather_tag else "模型基准评估"


# =========================================================================
# 4. 贝叶斯战力读取与赛后更新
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


def update_bayesian_after_match(home_team: str, away_team: str, home_goals: int, away_goals: int, league: str):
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
        {"team_name": home_team, "league": h.get("league") or league, "attack_mean": nh_am, "attack_var": nh_av, "defense_mean": nh_dm, "defense_var": nh_dv, "updated_at": now_iso},
        {"team_name": away_team, "league": a.get("league") or league, "attack_mean": na_am, "attack_var": na_av, "defense_mean": na_dm, "defense_var": na_dv, "updated_at": now_iso},
    ]).execute()


# =========================================================================
# 5. DFIS 对数线性 λ 计算 + Dixon-Coles 泊松比分矩阵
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
) -> tuple[float, float, float, dict]:
    A_H = math.log(max(0.35, float(home_prior["attack_mean"])) / LEAGUE_AVG_GOALS)
    D_H = -math.log(max(0.35, float(home_prior["defense_mean"])) / LEAGUE_AVG_GOALS)
    A_A = math.log(max(0.35, float(away_prior["attack_mean"])) / LEAGUE_AVG_GOALS)
    D_A = -math.log(max(0.35, float(away_prior["defense_mean"])) / LEAGUE_AVG_GOALS)

    ln_lam_h = BETA_0 + A_H - D_A + BETA_H + math.log(max(0.5, ai_home_mod * total_mod))
    ln_lam_a = BETA_0 + A_A - D_H + math.log(max(0.5, ai_away_mod * total_mod))

    base_lam_h = math.exp(ln_lam_h)
    base_lam_a = math.exp(ln_lam_a)

    if not is_live:
        lam_h = max(0.15, min(4.2, base_lam_h))
        lam_a = max(0.15, min(4.2, base_lam_a))
        base_h, base_a = 0, 0
    else:
        rem_minutes = max(2.5, 95.0 - float(minute))
        time_ratio = rem_minutes / 95.0

        red_h = espn_state.get("red_home", 0)
        red_a = espn_state.get("red_away", 0)
        red_factor_h = (0.76 ** red_h) * (1.18 ** red_a)
        red_factor_a = (0.76 ** red_a) * (1.18 ** red_h)

        late_boost_h, late_boost_a = 1.0, 1.0
        if minute >= 75:
            if curr_h < curr_a:
                late_boost_h = 1.15
            elif curr_a < curr_h:
                late_boost_a = 1.15
            else:
                late_boost_h = 1.06
                late_boost_a = 1.06

        lam_h = max(0.03, base_lam_h * time_ratio * red_factor_h * late_boost_h)
        lam_a = max(0.03, base_lam_a * time_ratio * red_factor_a * late_boost_a)
        base_h, base_a = curr_h, curr_a

    raw_matrix = {}
    total_mass = 0.0
    for dx in range(8):
        px = poisson_pmf(dx, lam_h)
        for dy in range(8):
            py = poisson_pmf(dy, lam_a)
            tau = dixon_coles_tau(dx, dy, lam_h, lam_a) if not is_live else 1.0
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
            score_probs[f"{fh}-{fa}"] = round(norm_p, 4)

    top_scores = dict(sorted(score_probs.items(), key=lambda x: x[1], reverse=True)[:12])
    return round(prob_h, 4), round(prob_d, 4), round(prob_a, 4), top_scores


# =========================================================================
# 6. ESPN 实时事件提取与五级节流控制
# =========================================================================
def parse_match_minute(display_clock: str, period: int) -> int:
    if not display_clock:
        return 0
    nums = [int(x) for x in re.findall(r"\d+", display_clock)]
    if not nums:
        return 45 if period == 2 else 0
    return nums[0] + (nums[1] if len(nums) > 1 else 0)


def fetch_espn_event_summary(league_slug: str, event_id: str) -> dict:
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{league_slug}/summary?event={event_id}"
    try:
        resp = requests.get(url, headers=BROWSER_HEADERS, timeout=8)
        resp.raise_for_status()
        data = resp.json()

        rosters = data.get("rosters", [])
        lineup_ready = (
            len(rosters) >= 2
            and len(rosters[0].get("roster", [])) >= 11
            and len(rosters[1].get("roster", [])) >= 11
        )

        comp = data.get("header", {}).get("competitions", [{}])[0]
        home_id, away_id = "", ""
        for c in comp.get("competitors", []):
            if c.get("homeAway") == "home":
                home_id = str(c.get("id", ""))
            elif c.get("homeAway") == "away":
                away_id = str(c.get("id", ""))

        key_events = []
        red_h, red_a = 0, 0
        for ev in data.get("keyEvents", []):
            ev_type = (ev.get("type", {}).get("text") or "").lower()
            tid = str(ev.get("team", {}).get("id", ""))
            if "red card" in ev_type:
                if tid == home_id:
                    red_h += 1
                elif tid == away_id:
                    red_a += 1
            if any(k in ev_type for k in ["goal", "red card", "yellow card", "substitution"]):
                ev_id = str(ev.get("id") or f"{ev_type}_{ev.get('clock', {}).get('displayValue', '')}")
                key_events.append(ev_id)

        return {
            "lineup_ready": lineup_ready,
            "red_home": red_h,
            "red_away": red_a,
            "events_sig": ",".join(sorted(key_events)),
        }
    except Exception:
        return {"lineup_ready": False, "red_home": 0, "red_away": 0, "events_sig": ""}


def check_five_tier_trigger(match_row: dict, status: str, minute: int, score_sig: str, espn_state: dict) -> tuple[bool, str, dict]:
    now = datetime.now(timezone.utc)
    updates = {}

    if status == "FINISHED":
        return False, "", updates

    if status in ("IN_PLAY", "PAUSED", "LIVE"):
        curr_hash = f"{score_sig}|{espn_state.get('events_sig', '')}"
        prev_hash = match_row.get("last_event_hash") or ""
        prev_bucket = match_row.get("last_minute_bucket")
        if prev_bucket is None:
            prev_bucket = -1

        curr_bucket = (minute // 15) if minute < 75 else minute

        if curr_hash != prev_hash:
            updates["last_event_hash"] = curr_hash
            updates["last_minute_bucket"] = max(prev_bucket, curr_bucket)
            updates["last_pred_at"] = now.isoformat()
            return True, f"关键事件 ({minute}')", updates

        if curr_bucket > prev_bucket:
            updates["last_minute_bucket"] = curr_bucket
            updates["last_pred_at"] = now.isoformat()
            label = f"冲刺滚球 ({minute}')" if minute >= 75 else f"{(minute // 15) * 15}分钟节点"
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
    return {"service": "DFIS BayesPoisson Engine", "status": "running"}


@app.get("/tick")
def run_tick():
    now = datetime.now(timezone.utc)
    window_start = now - timedelta(hours=36)
    window_end = now + timedelta(days=4)

    # ESPN 只支持单月(YYYYMM)或单日(YYYYMMDD)，不支持区间(-)
    months_to_fetch = {window_start.strftime("%Y%m"), window_end.strftime("%Y%m")}

    matches_scanned = 0
    triggered_events = []
    errors = []
    gemini_calls_this_tick = 0

    db_res = supabase.table("matches_history").select("*").order("match_date", desc=True).limit(250).execute()
    db_matches = {row["match_id"]: row for row in (db_res.data or [])}

    for slug, league_name in LEAGUES.items():
        events = []
        for ym in sorted(months_to_fetch):
            sb_url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={ym}&limit=200"
            try:
                resp = requests.get(sb_url, headers=BROWSER_HEADERS, timeout=10)
                resp.raise_for_status()
                events.extend(resp.json().get("events", []))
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
            status = "IN_PLAY" if state_type == "in" else ("FINISHED" if state_type == "post" else "SCHEDULED")

            minute = parse_match_minute(status_obj.get("displayClock", ""), int(status_obj.get("period", 1)))
            existing_row = db_matches.get(match_id)

            # 完赛比赛直接入库（无需调 Gemini）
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

            # 未完赛比赛：拉取天气 + Gemini 多维评估（每次 tick 最多 10 场，防超时）
            need_ai_enrich = (status != "FINISHED") and (not existing_row or not existing_row.get("ai_summary"))
            if need_ai_enrich and gemini_calls_this_tick < 10:
                weather_mod, weather_tag = fetch_match_weather(home_team, match_dt)
                ai_h, ai_a, ai_tot, ai_sum = analyze_prematch_with_gemini(
                    home_team, away_team, league_name, match_date_str, weather_tag
                )
                gemini_calls_this_tick += 1
                combined_total_mod = round(weather_mod * ai_tot, 3)

                if not existing_row:
                    existing_row = {
                        "match_id": match_id,
                        "league": league_name,
                        "match_date": match_date_str,
                        "home_team": home_team,
                        "away_team": away_team,
                        "home_score": home_score if status == "IN_PLAY" else None,
                        "away_score": away_score if status == "IN_PLAY" else None,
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
                    update_bayesian_after_match(home_team, away_team, home_score, away_score, league_name)
                    supabase.table("matches_history").update({
                        "status": "FINISHED",
                        "home_score": home_score,
                        "away_score": away_score,
                        "bayesian_updated": True,
                    }).eq("match_id", match_id).execute()
                    triggered_events.append(f"{home_team} vs {away_team} [完赛贝叶斯更新 {home_score}-{away_score}]")
                continue

            minutes_to_kickoff = (match_dt - now).total_seconds() / 60.0
            need_summary = (status == "IN_PLAY") or (-15 <= minutes_to_kickoff <= 100 and not existing_row.get("lineup_confirmed"))
            espn_state = fetch_espn_event_summary(slug, event_id) if need_summary else {}

            score_sig = f"{home_score}-{away_score}"
            should_run, stage_label, state_updates = check_five_tier_trigger(
                existing_row, status, minute, score_sig, espn_state
            )

            base_update = {
                "status": status,
                "home_score": home_score if status == "IN_PLAY" else None,
                "away_score": away_score if status == "IN_PLAY" else None,
            }

            if not should_run:
                if existing_row.get("status") != status:
                    supabase.table("matches_history").update(base_update).eq("match_id", match_id).execute()
                continue

            home_prior = get_or_init_team_prior(home_team, league_name)
            away_prior = get_or_init_team_prior(away_team, league_name)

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
            )

            supabase.table("prediction_snapshots").insert({
                "match_id": match_id,
                "stage_label": stage_label,
                "minute": minute if status == "IN_PLAY" else 0,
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
