import os
import json
import traceback
import datetime
import requests
import numpy as np
from scipy.stats import poisson
from fastapi import FastAPI
from supabase import create_client
from google import genai

app = FastAPI()

state_cache = {}

def get_clients():
    missing = [k for k in ["SUPABASE_URL", "SUPABASE_KEY", "GEMINI_API_KEY", "FOOTBALL_DATA_TOKEN"] if not os.environ.get(k)]
    if missing:
        raise ValueError(f"Render 环境变量缺失以下配置: {', '.join(missing)}")
    
    db = create_client(os.environ["SUPABASE_URL"].strip().rstrip("/"), os.environ["SUPABASE_KEY"].strip())
    ai_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip())
    fd_token = os.environ["FOOTBALL_DATA_TOKEN"].strip()
    return db, ai_client, fd_token

def analyze_pre_match_ai(ai_client, home_team: str, away_team: str, league: str) -> dict:
    prompt = f"""
    你是一个严谨的足球量化特征提取器。请评估 {league} 比赛：{home_team} (主) vs {away_team} (客) 的最新赛前动态。
    严格输出 JSON 格式，不要多余文字：
    {{"home_mod": 1.0, "away_mod": 1.0, "summary": "一句话总结核心伤停或战意影响（限30字内）"}}
    规则：无重大主力伤缺保持 1.0；核心射手/中卫伤缺下调至 0.85~0.95；对手防线崩盘可微调进攻方至 1.05~1.10。
    """
    try:
        resp = ai_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config={"response_mime_type": "application/json"}
        )
        data = json.loads(resp.text)
        h_mod = 1.0 + 0.5 * (float(data.get("home_mod", 1.0)) - 1.0)
        a_mod = 1.0 + 0.5 * (float(data.get("away_mod", 1.0)) - 1.0)
        return {"home_mod": round(h_mod, 3), "away_mod": round(a_mod, 3), "summary": data.get("summary", "正常备战")}
    except Exception as e:
        return {"home_mod": 1.0, "away_mod": 1.0, "summary": f"基准预测(AI跳过:{str(e)[:20]})"}

def calculate_poisson(h_att, h_def, a_att, a_def, minute=0, curr_h=0, curr_a=0, h_red=0, a_red=0, ai_h=1.0, ai_a=1.0):
    league_avg, home_adv = 1.40, 1.12
    rem_ratio = (90 - minute + 3.0) / 93.0 if minute < 90 else 2.5 / 93.0
    lam_h = (h_att * a_def / league_avg) * home_adv * ai_h * (0.80 ** h_red) * (1.25 ** a_red) * rem_ratio
    lam_a = (a_att * h_def / league_avg) * ai_a * (0.80 ** a_red) * (1.25 ** h_red) * rem_ratio

    max_g = 7
    p_h = [poisson.pmf(i, lam_h) for i in range(max_g)]
    p_a = [poisson.pmf(j, lam_a) for j in range(max_g)]

    prob_h, prob_d, prob_a = 0.0, 0.0, 0.0
    scores = {}
    for i in range(max_g):
        for j in range(max_g):
            p = p_h[i] * p_a[j]
            fh, fa = curr_h + i, curr_a + j
            scores[f"{fh}-{fa}"] = scores.get(f"{fh}-{fa}", 0) + p
            if fh > fa: prob_h += p
            elif fh == fa: prob_d += p
            else: prob_a += p

    tot = prob_h + prob_d + prob_a
    top3 = dict(sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3])
    top3 = {k: round(v / tot, 3) for k, v in top3.items()}
    return round(prob_h / tot, 4), round(prob_d / tot, 4), round(prob_a / tot, 4), top3

def update_bayesian_memory(db, home_team, away_team, fthg, ftag):
    res = db.table("team_bayesian_priors").select("*").in_("team_name", [home_team, away_team]).execute()
    if len(res.data) < 2:
        return
    t_map = {r["team_name"]: r for r in res.data}
    h, a = t_map[home_team], t_map[away_team]

    lr_h = min(0.12, h["attack_var"])
    lr_a = min(0.12, a["attack_var"])

    new_h_att = max(0.3, h["attack_mean"] + lr_h * (fthg - h["attack_mean"]))
    new_h_def = max(0.3, h["defense_mean"] + lr_h * (ftag - h["defense_mean"]))
    new_a_att = max(0.3, a["attack_mean"] + lr_a * (ftag - a["attack_mean"]))
    new_a_def = max(0.3, a["defense_mean"] + lr_a * (fthg - a["defense_mean"]))

    db.table("team_bayesian_priors").upsert([
        {"team_name": home_team, "attack_mean": round(new_h_att, 4), "defense_mean": round(new_h_def, 4), "attack_var": round(max(0.01, h["attack_var"] * 0.98), 4)},
        {"team_name": away_team, "attack_mean": round(new_a_att, 4), "defense_mean": round(new_a_def, 4), "attack_var": round(max(0.01, a["attack_var"] * 0.98), 4)}
    ]).execute()

@app.get("/")
def home():
    return {"status": "running", "msg": "Football Bayesian Engine is active"}

@app.get("/tick")
def heartbeat_tick():
    try:
        db, ai_client, fd_token = get_clients()
        now = datetime.datetime.now(datetime.timezone.utc)
        date_from = (now - datetime.timedelta(days=1)).strftime("%Y-%m-%d")
        date_to = (now + datetime.timedelta(days=2)).strftime("%Y-%m-%d")

        # 使用 join 拼接路径 + params 字典传参，彻底防止复制粘贴吞掉斜杠和问号
        host = "api" + "." + "football-data.org"
        url = f"https://{host}/v4/matches"
        query_params = {
            "dateFrom": date_from,
            "dateTo": date_to,
            "competitions": "PL,PD,SA,BL1,FL1,CL"
        }
        resp = requests.get(url, headers={"X-Auth-Token": fd_token}, params=query_params, timeout=15)
        if resp.status_code != 200:
            return {"status": "football_api_error", "code": resp.status_code, "detail": resp.text[:200]}

        matches = resp.json().get("matches", [])
        priors_res = db.table("team_bayesian_priors").select("*").execute()
        priors = {r["team_name"]: r for r in priors_res.data}

        triggered = []
        for m in matches:
            mid = str(m["id"])
            status = m["status"]
            h_name = m["homeTeam"].get("shortName") or m["homeTeam"].get("name")
            a_name = m["awayTeam"].get("shortName") or m["awayTeam"].get("name")
            league = m["competition"]["name"]
            utc_date = datetime.datetime.fromisoformat(m["utcDate"].replace("Z", "+00:00"))
            
            h_p = priors.get(h_name, {"attack_mean": 1.35, "defense_mean": 1.35})
            a_p = priors.get(a_name, {"attack_mean": 1.35, "defense_mean": 1.35})

            prev = state_cache.get(mid, {})
            should_run, stage, minute = False, "", 0
            curr_h = (m.get("score") or {}).get("fullTime", {}).get("home") or 0
            curr_a = (m.get("score") or {}).get("fullTime", {}).get("away") or 0

            if status in ["SCHEDULED", "TIMED"]:
                hours_to_ko = (utc_date - now).total_seconds() / 3600.0
                if 20 <= hours_to_ko <= 26 and not prev.get("d1"):
                    should_run, stage, prev["d1"] = True, "赛前1天", True
                elif 1.2 <= hours_to_ko <= 4 and not prev.get("d0"):
                    should_run, stage, prev["d0"] = True, "比赛当天", True
                elif 0 <= hours_to_ko <= 1.1 and not prev.get("lineup"):
                    should_run, stage, prev["lineup"] = True, "首发阶段", True

            elif status in ["IN_PLAY", "PAUSED"]:
                minute = int((now - utc_date).total_seconds() // 60)
                minute = max(1, min(95, minute if minute <= 45 else minute - 15))
                score_sig = f"{curr_h}-{curr_a}"
                
                if prev.get("last_score") and prev["last_score"] != score_sig:
                    should_run, stage = True, f"进球大事件 ({score_sig})"
                elif minute >= 75 and (now.timestamp() - prev.get("last_run_ts", 0)) >= 45:
                    should_run, stage = True, f"最后15分钟冲刺 ({minute}')"
                elif (minute // 15) > prev.get("last_q", -1):
                    should_run, stage = True, f"常规节点 ({(minute//15)*15}')"
                    prev["last_q"] = minute // 15
                prev["last_score"] = score_sig

            elif status == "FINISHED" and not prev.get("finished"):
                update_bayesian_memory(db, h_name, a_name, curr_h, curr_a)
                db.table("matches_history").upsert({
                    "match_id": mid, "league": league, "match_date": m["utcDate"],
                    "home_team": h_name, "away_team": a_name,
                    "home_score": curr_h, "away_score": curr_a, "status": "FINISHED"
                }).execute()
                prev["finished"] = True
                triggered.append(f"{h_name} vs {a_name} [赛后记忆已更新]")

            if should_run:
                ai_info = prev.get("ai_info")
                if not ai_info and status in ["SCHEDULED", "TIMED"]:
                    ai_info = analyze_pre_match_ai(ai_client, h_name, a_name, league)
                    prev["ai_info"] = ai_info
                ai_info = ai_info or {"home_mod": 1.0, "away_mod": 1.0, "summary": ""}

                ph, pd_val, pa, top3 = calculate_poisson(
                    h_p["attack_mean"], h_p["defense_mean"], a_p["attack_mean"], a_p["defense_mean"],
                    minute=minute, curr_h=curr_h, curr_a=curr_a, ai_h=ai_info["home_mod"], ai_a=ai_info["away_mod"]
                )
                db.table("matches_history").upsert({
                    "match_id": mid, "league": league, "match_date": m["utcDate"],
                    "home_team": h_name, "away_team": a_name,
                    "home_score": curr_h, "away_score": curr_a, "status": status,
                    "ai_home_mod": ai_info["home_mod"], "ai_away_mod": ai_info["away_mod"], "ai_summary": ai_info["summary"]
                }).execute()
                db.table("prediction_snapshots").insert({
                    "match_id": mid, "stage_label": stage, "minute": minute,
                    "prob_home": ph, "prob_draw": pd_val, "prob_away": pa, "top_scores": top3
                }).execute()
                prev["last_run_ts"] = now.timestamp()
                triggered.append(f"{h_name} vs {a_name} [{stage}]")

            state_cache[mid] = prev

        return {
            "status": "ok",
            "time": now.isoformat(),
            "matches_scanned": len(matches),
            "triggered_count": len(triggered),
            "events": triggered
        }
    except Exception as e:
        return {
            "status": "error",
            "error_type": type(e).__name__,
            "error_msg": str(e),
            "trace": traceback.format_exc().splitlines()[-3:]
        }
