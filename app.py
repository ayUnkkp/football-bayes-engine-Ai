import os
import re
import json
import math
import requests
from datetime import datetime, timezone, timedelta
from fastapi import FastAPI
from supabase import create_client, Client

app = FastAPI(title="BayesPoisson Football Engine")

# =========================================================================
# 1. 环境变量配置（在 Render Dashboard -> Environment 中填入，切勿硬编码）
# =========================================================================
SUPABASE_URL = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "").strip()  # 后端使用 sb_secret_... 密钥
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# 覆盖欧冠 + 五大联赛（ESPN 免费高速实时数据源）
LEAGUES = {
    "uefa.champions": "Champions League",
    "eng.1": "Premier League",
    "esp.1": "La Liga",
    "ita.1": "Serie A",
    "ger.1": "Bundesliga",
    "fra.1": "Ligue 1",
}

# 跨数据源队名映射（将 ESPN 队名对齐到 Colab 初始化的 football-data.co.uk 名称）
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
    "Paris Saint-Germain": "Paris SG",
    "Saint-Étienne": "St Etienne",
    "Olympique Lyonnais": "Lyon",
    "Olympique de Marseille": "Marseille",
    "AS Monaco": "Monaco",
    "Stade Brestois 29": "Brest",
    "Stade Rennais": "Rennes",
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
    "VfL Wolfsburg": "Wolfsburg",
    "SV Werder Bremen": "Werder Bremen",
    "1. FC Heidenheim 1846": "Heidenheim",
    "FC St. Pauli": "St Pauli",
    "Holstein Kiel": "Holstein Kiel",
}

LEAGUE_AVG_GOALS = 1.35
HOME_ADVANTAGE = 1.12
DIXON_COLES_RHO = -0.11


def normalize_team_name(raw_name: str) -> str:
    return TEAM_ALIASES.get(raw_name, raw_name)


# =========================================================================
# 2. 贝叶斯球队战力读取与赛后在线进化
# =========================================================================
def get_or_init_team_prior(team_name: str, league: str) -> dict:
    """读取球队贝叶斯参数；若为欧冠非五大联赛新球队，自动按联赛均值初始化"""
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
    """完赛后贝叶斯共轭更新（加入过程漂移噪声防止方差坍缩）"""
    h = get_or_init_team_prior(home_team, league)
    a = get_or_init_team_prior(away_team, league)

    # 过程噪声，确保模型对赛季中段状态变化保持灵敏度
    drift_noise = 0.004
    h_att_var = min(0.40, float(h["attack_var"]) + drift_noise)
    h_def_var = min(0.40, float(h["defense_var"]) + drift_noise)
    a_att_var = min(0.40, float(a["attack_var"]) + drift_noise)
    a_def_var = min(0.40, float(a["defense_var"]) + drift_noise)

    # 根据对手防守强弱归一化本场表现
    obs_h_att = (home_goals / HOME_ADVANTAGE) * (LEAGUE_AVG_GOALS / max(0.5, float(a["defense_mean"])))
    obs_a_def = obs_h_att
    obs_a_att = away_goals * (LEAGUE_AVG_GOALS / max(0.5, float(h["defense_mean"])))
    obs_h_def = obs_a_att

    obs_var = 1.0

    def bayes_step(prior_m, prior_v, obs_val):
        post_v = 1.0 / (1.0 / prior_v + 1.0 / obs_var)
        post_m = post_v * (prior_m / prior_v + obs_val / obs_var)
        return round(post_m, 4), round(post_v, 4)

    new_h_att_m, new_h_att_v = bayes_step(float(h["attack_mean"]), h_att_var, obs_h_att)
    new_h_def_m, new_h_def_v = bayes_step(float(h["defense_mean"]), h_def_var, obs_h_def)
    new_a_att_m, new_a_att_v = bayes_step(float(a["attack_mean"]), a_att_var, obs_a_att)
    new_a_def_m, new_a_def_v = bayes_step(float(a["defense_mean"]), a_def_var, obs_a_def)

    now_iso = datetime.now(timezone.utc).isoformat()
    supabase.table("team_bayesian_priors").upsert([
        {
            "team_name": home_team,
            "league": h.get("league") or league,
            "attack_mean": new_h_att_m,
            "attack_var": new_h_att_v,
            "defense_mean": new_h_def_m,
            "defense_var": new_h_def_v,
            "updated_at": now_iso,
        },
        {
            "team_name": away_team,
            "league": a.get("league") or league,
            "attack_mean": new_a_att_m,
            "attack_var": new_a_att_v,
            "defense_mean": new_a_def_m,
            "defense_var": new_a_def_v,
            "updated_at": now_iso,
        },
    ]).execute()


# =========================================================================
# 3. Gemini 2.5 Flash 赛前基本面与伤停战意分析（带阻尼保护）
# =========================================================================
def analyze_prematch_with_gemini(home_team: str, away_team: str, league: str, match_date: str) -> tuple[float, float, str]:
    if not GEMINI_API_KEY:
        return 1.0, 1.0, ""

    prompt = (
        f"分析足球比赛：{league}，{home_team}（主）vs {away_team}（客），开球时间 {match_date}。"
        f"基于近期伤停、赛程密集度与战意，输出主客队预期进球修正系数（范围严格限制在 0.88 到 1.12 之间，正常为 1.0）及80字以内中文简评。"
        f'严格返回 JSON：{{"home_mod": 1.0, "away_mod": 1.0, "summary": "..."}}'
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
        h_mod = max(0.88, min(1.12, float(parsed.get("home_mod", 1.0))))
        a_mod = max(0.88, min(1.12, float(parsed.get("away_mod", 1.0))))
        summary = str(parsed.get("summary", ""))[:220]
        return round(h_mod, 3), round(a_mod, 3), summary
    except Exception:
        return 1.0, 1.0, ""


# =========================================================================
# 4. Dixon-Coles 泊松精确比分矩阵与滚球动态推演
# =========================================================================
def poisson_pmf(k: int, lam: float) -> float:
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return (lam ** k) * math.exp(-lam) / math.factorial(k)


def dixon_coles_tau(x: int, y: int, lam_h: float, lam_a: float, rho: float = DIXON_COLES_RHO) -> float:
    if x == 0 and y == 0:
        return max(0.1, 1.0 - lam_h * lam_a * rho)
    elif x == 0 and y == 1:
        return max(0.1, 1.0 + lam_h * rho)
    elif x == 1 and y == 0:
        return max(0.1, 1.0 + lam_a * rho)
    elif x == 1 and y == 1:
        return max(0.1, 1.0 - rho)
    return 1.0


def compute_match_probabilities(
    home_prior: dict,
    away_prior: dict,
    ai_home_mod: float,
    ai_away_mod: float,
    is_live: bool,
    minute: int,
    curr_h: int,
    curr_a: int,
    espn_state: dict,
) -> tuple[float, float, float, dict]:
    """计算胜平负概率与精确比分矩阵"""
    base_lam_h = (float(home_prior["attack_mean"]) * float(away_prior["defense_mean"]) / LEAGUE_AVG_GOALS) * HOME_ADVANTAGE * ai_home_mod
    base_lam_a = (float(away_prior["attack_mean"]) * float(home_prior["defense_mean"]) / LEAGUE_AVG_GOALS) * ai_away_mod

    if not is_live:
        lam_h = max(0.15, min(4.2, base_lam_h))
        lam_a = max(0.15, min(4.2, base_lam_a))
        base_h, base_a = 0, 0
    else:
        # 剩余时间衰减（按 95 分钟全场基准，90+ 补时保留最小权重窗口）
        rem_minutes = max(2.5, 95.0 - float(minute))
        time_ratio = rem_minutes / 95.0

        # 红牌惩罚与多打少红利
        red_h = espn_state.get("red_home", 0)
        red_a = espn_state.get("red_away", 0)
        red_factor_h = (0.76 ** red_h) * (1.18 ** red_a)
        red_factor_a = (0.76 ** red_a) * (1.18 ** red_h)

        # 末段 75' 后比分落后或打平时的战术压上系数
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

    # 计算 0..7 额外进球联合分布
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

    # 保留概率最高的 12 个波胆写入快照
    top_scores = dict(sorted(score_probs.items(), key=lambda x: x[1], reverse=True)[:12])
    return round(prob_h, 4), round(prob_d, 4), round(prob_a, 4), top_scores


# =========================================================================
# 5. ESPN 数据拉取与五级节流触发器
# =========================================================================
def parse_match_minute(display_clock: str, period: int) -> int:
    """将 '45'+2'' 或 '90'+3'' 解析为连续递进的整型分钟数，确保补时每分钟可区分"""
    if not display_clock:
        return 0
    nums = [int(x) for x in re.findall(r"\d+", display_clock)]
    if not nums:
        return 45 if period == 2 else 0
    base_min = nums[0]
    added_min = nums[1] if len(nums) > 1 else 0
    return base_min + added_min


def fetch_espn_event_summary(league_slug: str, event_id: str) -> dict:
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{league_slug}/summary?event={event_id}"
    try:
        resp = requests.get(url, timeout=8)
        resp.raise_for_status()
        data = resp.json()

        rosters = data.get("rosters", [])
        lineup_ready = (
            len(rosters) >= 2
            and len(rosters[0].get("roster", [])) >= 11
            and len(rosters[1].get("roster", [])) >= 11
        )

        # 确定主客队 ID 以统计红牌数
        comp = data.get("header", {}).get("competitions", [{}])[0]
        home_team_id, away_team_id = "", ""
        for c in comp.get("competitors", []):
            if c.get("homeAway") == "home":
                home_team_id = str(c.get("id", ""))
            elif c.get("homeAway") == "away":
                away_team_id = str(c.get("id", ""))

        key_events = []
        red_home, red_away = 0, 0
        for ev in data.get("keyEvents", []):
            ev_type = (ev.get("type", {}).get("text") or "").lower()
            team_id = str(ev.get("team", {}).get("id", ""))
            if "red card" in ev_type:
                if team_id == home_team_id:
                    red_home += 1
                elif team_id == away_team_id:
                    red_away += 1

            if any(k in ev_type for k in ["goal", "red card", "yellow card", "substitution"]):
                ev_id = str(ev.get("id") or f"{ev_type}_{ev.get('clock', {}).get('displayValue', '')}")
                key_events.append(ev_id)

        return {
            "lineup_ready": lineup_ready,
            "red_home": red_home,
            "red_away": red_away,
            "events_sig": ",".join(sorted(key_events)),
        }
    except Exception:
        return {"lineup_ready": False, "red_home": 0, "red_away": 0, "events_sig": ""}


def check_five_tier_trigger(match_row: dict, status: str, minute: int, score_sig: str, espn_state: dict) -> tuple[bool, str, dict]:
    """
    五级更新频率控制器：
    1. 赛前每 6 小时 1 次
    2. 赛前出官方 11 人首发 1 次
    3. 比赛中关键事件（进球/红牌/黄牌/换人）即时 1 次
    4. 比赛 0'~74' 每 15 分钟 1 次
    5. 比赛 75'~90'+ 每 1 分钟高频更新
    """
    now = datetime.now(timezone.utc)
    updates = {}

    if status == "FINISHED":
        return False, "", updates

    # --- 比赛进行中 ---
    if status in ("IN_PLAY", "PAUSED", "LIVE"):
        curr_hash = f"{score_sig}|{espn_state.get('events_sig', '')}"
        prev_hash = match_row.get("last_event_hash") or ""
        prev_bucket = match_row.get("last_minute_bucket")
        if prev_bucket is None:
            prev_bucket = -1

        # 0~74分钟按15分钟分桶(0,1,2,3,4)；75分钟起按每分钟分桶(75,76,77...)
        curr_bucket = (minute // 15) if minute < 75 else minute

        # 优先级 1：关键事件（进球、红牌、黄牌、换人）发生变化 -> 立刻重算
        if curr_hash != prev_hash:
            updates["last_event_hash"] = curr_hash
            updates["last_minute_bucket"] = max(prev_bucket, curr_bucket)
            updates["last_pred_at"] = now.isoformat()
            return True, f"关键事件 ({minute}')", updates

        # 优先级 2：跨过 15 分钟常规节点，或处于 75' 后每分钟冲刺阶段
        if curr_bucket > prev_bucket:
            updates["last_minute_bucket"] = curr_bucket
            updates["last_pred_at"] = now.isoformat()
            label = f"冲刺滚球 ({minute}')" if minute >= 75 else f"{(minute // 15) * 15}分钟节点"
            return True, label, updates

        return False, "", updates

    # --- 赛前阶段 ---
    # 优先级 3：官方 11 人首发名单首次公布 -> 触发 1 次校准
    if espn_state.get("lineup_ready") and not match_row.get("lineup_confirmed"):
        updates["lineup_confirmed"] = True
        updates["last_pred_at"] = now.isoformat()
        return True, "官方首发已出", updates

    # 优先级 4：赛前基准 / 每 6 小时定期更新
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
# 6. 主巡检路由（供 Cron-job 每分钟调用）
# =========================================================================
@app.get("/")
def health_check():
    return {"service": "BayesPoisson Engine", "status": "running"}


@app.get("/tick")
def run_tick():
    now = datetime.now(timezone.utc)
    matches_scanned = 0
    triggered_events = []

    # 预加载数据库现有比赛状态字典，减少查询次数
    db_matches_res = supabase.table("matches_history").select("*").order("match_date", desc=True).limit(200).execute()
    db_matches = {row["match_id"]: row for row in (db_matches_res.data or [])}

    for slug, league_name in LEAGUES.items():
        sb_url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"
        try:
            resp = requests.get(sb_url, timeout=10)
            resp.raise_for_status()
            events = resp.json().get("events", [])
        except Exception:
            continue

        for ev in events:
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
            state_type = status_obj.get("type", {}).get("state", "pre")  # pre / in / post
            if state_type == "in":
                status = "IN_PLAY"
            elif state_type == "post":
                status = "FINISHED"
            else:
                status = "SCHEDULED"

            match_date_str = ev.get("date", now.isoformat())
            try:
                match_dt = datetime.fromisoformat(match_date_str.replace("Z", "+00:00"))
            except Exception:
                match_dt = now

            minute = parse_match_minute(status_obj.get("displayClock", ""), int(status_obj.get("period", 1)))
            existing_row = db_matches.get(match_id)

            # A. 首次见到的新比赛：写入 matches_history 并拉取一次 Gemini 情报
            if not existing_row:
                ai_h, ai_a, ai_sum = analyze_prematch_with_gemini(home_team, away_team, league_name, match_date_str)
                existing_row = {
                    "match_id": match_id,
                    "league": league_name,
                    "match_date": match_date_str,
                    "home_team": home_team,
                    "away_team": away_team,
                    "home_score": home_score if status != "SCHEDULED" else None,
                    "away_score": away_score if status != "SCHEDULED" else None,
                    "status": status,
                    "ai_home_mod": ai_h,
                    "ai_away_mod": ai_a,
                    "ai_summary": ai_sum,
                    "bayesian_updated": False,
                    "last_pred_at": None,
                    "lineup_confirmed": False,
                    "last_event_hash": "",
                    "last_minute_bucket": -1,
                }
                supabase.table("matches_history").upsert(existing_row).execute()

            # B. 已完赛且尚未更新贝叶斯参数 -> 执行赛后学习进化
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

            # C. 仅在比赛进行中或距开球 100 分钟内请求详情接口（省流量、防超时）
            minutes_to_kickoff = (match_dt - now).total_seconds() / 60.0
            need_summary = (status == "IN_PLAY") or (-15 <= minutes_to_kickoff <= 100 and not existing_row.get("lineup_confirmed"))
            espn_state = fetch_espn_event_summary(slug, event_id) if need_summary else {}

            # D. 检查五级触发闸门
            score_sig = f"{home_score}-{away_score}"
            should_run, stage_label, state_updates = check_five_tier_trigger(
                existing_row, status, minute, score_sig, espn_state
            )

            # 同步最新状态/比分
            base_update = {
                "status": status,
                "home_score": home_score if status == "IN_PLAY" else None,
                "away_score": away_score if status == "IN_PLAY" else None,
            }

            if not should_run:
                if existing_row.get("status") != status:
                    supabase.table("matches_history").update(base_update).eq("match_id", match_id).execute()
                continue

            # E. 执行泊松概率矩阵计算并写入快照
            home_prior = get_or_init_team_prior(home_team, league_name)
            away_prior = get_or_init_team_prior(away_team, league_name)

            prob_h, prob_d, prob_a, top_scores = compute_match_probabilities(
                home_prior=home_prior,
                away_prior=away_prior,
                ai_home_mod=float(existing_row.get("ai_home_mod") or 1.0),
                ai_away_mod=float(existing_row.get("ai_away_mod") or 1.0),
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
    }
