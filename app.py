import os
import json
import traceback
import datetime
import requests
from scipy.stats import poisson
from fastapi import FastAPI
from supabase import create_client
from google import genai

app = FastAPI()
state_cache = {}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
}

ESPN_LEAGUES = {
    "PL": "eng.1",
    "PD": "esp.1",
    "SA": "ita.1",
    "BL1": "ger.1",
    "FL1": "fra.1",
    "CL": "uefa.champions"
}

def get_clients():
    db = create_client(os.environ["SUPABASE_URL"].strip().rstrip("/"), os.environ["SUPABASE_KEY"].strip())
    ai_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip())
    fd_token = os.environ["FOOTBALL_DATA_TOKEN"].strip()
    return db, ai_client, fd_token

def fetch_live_events_espn(comp_code: str, home_name: str, away_name: str) -> dict:
    slug = ESPN_LEAGUES.get(comp_code)
    if not slug:
        return {}
    try:
        host = "site.api" + "." + "espn.com"
        url = f"https://{host}/apis/site/v2/sports/soccer/{slug}/scoreboard"
        resp = requests.get(url, headers=HEADERS, timeout=8)
        if resp.status_code != 200:
            return {}
        for ev in resp.json().get("events", []):
            comps = ev.get("competitions", [{}])[0]
            competitors = comps.get("competitors", [])
            if len(competitors) < 2:
                continue
            names = [c.get("team", {}).get("shortDisplayName", "").lower() for c in competitors]
            if any(home_name[:4].lower() in n for n in names) or any(away_name[:4].lower() in n for n in names):
                has_lineup = any(len(c.get("roster", [])) >= 11 for c in competitors)
                h_red, a_red, h_yel, a_yel, subs = 0, 0, 0, 0, 0
                latest_note = ""
                for det in comps.get("details", []):
                    t_text = det.get("type", {}).get("text", "").lower()
                    is_home = det.get("team", {}).get("id") == competitors[0].get("id")
                    if "red" in t_text:
                        if is_home: h_red += 1
                        else: a_red += 1
                        latest_note = "红牌大事件"
                    elif "yellow" in t_text:
                        if is_home: h_yel += 1
                        else: a_yel += 1
                        latest_note = "黄牌警告"
                    elif "sub" in t_text:
                        subs += 1
                        latest_note = "战术换人"
                return {
                    "has_lineup": has_lineup,
                    "h_red": h_red, "a_red": a_red,
                    "h_yel": h_yel, "a_yel": a_yel,
                    "subs": subs, "latest_note": latest_note
                }
    except Exception:
        pass
    return {}

def analyze_pre_match_ai(ai_client, home_team: str, away_team: str, league: str, is_lineup: bool) -> dict:
    stage_hint = "官方首发名单已公布" if is_lineup else "赛前伤停与战意情报"
    prompt = f"""
    评估 {league} 比赛：{home_team}(主) vs {away_team}(客)（当前阶段：{stage_hint}）。
    严格返回JSON，不要多余文字：
    {{"home_mod": 1.0, "away_mod": 1.0, "summary": "限28字内总结核心伤停/首发影响"}}
    规则：正常保持1.0；核心缺阵下调至0.85~0.95；对手防线受损上调至1.05~1.10。
    """
    try:
        resp = ai_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config={"response_mime_type": "application/json"}
        )
        d = json.loads(resp.text)
        h_m = 1.0 + 0.5 * (float(d.get("home_mod", 1.0)) - 1.0)
        a_m = 1.0 + 0.5 * (float(d.get("away_mod", 1.0)) - 1.0)
        return {"home_mod": round(h_m, 3), "away_mod": round(a_m, 3), "summary": d.get("summary", "正常备战")}
    except Exception:
        return {"home_mod": 1.0, "away_mod": 1.0, "summary": "基准量化预测"}

def calculate_poisson(h_att, h_def, a_att, a_def, minute=0, curr_h=0, curr_a=0, h_red=0, a_red=0, h_yel=0, a_yel=0, ai_h=1.0, ai_a=1.0):
    league_avg, home_adv = 1.40, 1.12
    rem_ratio = (90 - minute + 3.0) / 93.0 if minute < 90 else 2.5 / 93.0
    
    # 红牌大幅折损 + 黄牌累计防守受限微调
    red_h_att, red_a_att = 0.80 ** h_red, 0.80 ** a_red
    card_h_def = (1.25 ** h_red) * (1.02 ** min(h_yel, 4))
    card_a_def = (1.25 ** a_red) * (1.02 ** min(a_yel, 4))

    lam_h = (h_att * a_def / league_avg) * home_adv * ai_h * red_h_att * card_a_def * rem_ratio
    lam_a = (a_att * h_def / league_avg) * ai_a * red_a_att * card_h_def * rem_ratio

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

    lr_h, lr_a = min(0.12, h["attack_var"]), min(0.12, a["attack_var"])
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
    return {"status": "running", "msg": "Football Bayesian Engine V2 Active"}

@app.get("/tick")
def heartbeat_tick():
    try:
        db, ai_client, fd_token = get_clients()
        now = datetime.datetime.now(datetime.timezone.utc)
        d_from = (now - datetime.timedelta(days=1)).strftime("%Y-%m-%d")
        d_to = (now + datetime.timedelta(days=2)).strftime("%Y-%m-%d")

        host = "api" + "." + "football-data.org"
        url = f"https://{host}/v4/matches"
        params = {"dateFrom": d_from, "dateTo": d_to, "competitions": "PL,PD,SA,BL1,FL1,CL"}
        resp = requests.get(url, headers={"X-Auth-Token": fd_token}, params=params, timeout=15)
        if resp.status_code != 200:
            return {"status": "api_err", "code": resp.status_code}

        matches = resp.json().get("matches", [])
        priors = {r["team_name"]: r for r in db.table("team_bayesian_priors").select("*").execute().data}
        triggered = []

        for m in matches:
            mid = str(m["id"])
            status = m["status"]
            comp_code = m["competition"]["code"]
            league = m["competition"]["name"]
            h_name = m["homeTeam"].get("shortName") or m["homeTeam"].get("name")
            a_name = m["awayTeam"].get("shortName") or m["awayTeam"].get("name")
            utc_date = datetime.datetime.fromisoformat(m["utcDate"].replace("Z", "+00:00"))
            hours_to_ko = (utc_date - now).total_seconds() / 3600.0

            h_p = priors.get(h_name, {"attack_mean": 1.35, "defense_mean": 1.35})
            a_p = priors.get(a_name, {"attack_mean": 1.35, "defense_mean": 1.35})
            prev = state_cache.get(mid, {})
            should_run, stage, minute, is_lineup_now = False, "", 0, False
            curr_h = (m.get("score") or {}).get("fullTime", {}).get("home") or 0
            curr_a = (m.get("score") or {}).get("fullTime", {}).get("away") or 0
            ev_data = {}

            if status in ["SCHEDULED", "TIMED"]:
                if 0 <= hours_to_ko <= 24 and not prev.get("daily"):
                    should_run, stage, prev["daily"] = True, "每日赛前预测", True
                if 0 <= hours_to_ko <= 1.2 and not prev.get("lineup"):
                    ev_data = fetch_live_events_espn(comp_code, h_name, a_name)
                    if ev_data.get("has_lineup"):
                        should_run, stage, is_lineup_now, prev["lineup"] = True, "官方首发已出", True, True
            elif status in ["IN_PLAY", "PAUSED"]:
                minute = max(1, min(95, int((now - utc_date).total_seconds() // 60)))
                ev_data = fetch_live_events_espn(comp_code, h_name, a_name)
                sig = f"{curr_h}-{curr_a}-{ev_data.get('h_red',0)}-{ev_data.get('a_red',0)}-{ev_data.get('h_yel',0)}-{ev_data.get('a_yel',0)}-{ev_data.get('subs',0)}"
                if prev.get("sig") and prev["sig"] != sig:
                    should_run, stage = True, f"关键事件({ev_data.get('latest_note') or '进球'})"
                elif minute >= 75 and (now.timestamp() - prev.get("last_ts", 0)) >= 45:
                    should_run, stage = True, f"最后15分钟冲刺({minute}')"
                elif (minute // 15) > prev.get("q", -1):
                    should_run, stage, prev["q"] = True, f"常规节点({(minute//15)*15}')", minute // 15
                prev["sig"] = sig
            elif status == "FINISHED" and not prev.get("done"):
                update_bayesian_memory(db, h_name, a_name, curr_h, curr_a)
                prev["done"] = True
                triggered.append(f"{h_name} vs {a_name}[赛后学习]")

            if should_run:
                ai = prev.get("ai")
                if not ai or is_lineup_now:
                    ai = analyze_pre_match_ai(ai_client, h_name, a_name, league, is_lineup_now)
                    prev["ai"] = ai
                ph, pd_v, pa, top3 = calculate_poisson(
                    h_p["attack_mean"], h_p["defense_mean"], a_p["attack_mean"], a_p["defense_mean"],
                    minute, curr_h, curr_a, ev_data.get("h_red",0), ev_data.get("a_red",0),
                    ev_data.get("h_yel",0), ev_data.get("a_yel",0), ai["home_mod"], ai["away_mod"]
                )
                db.table("matches_history").upsert({"match_id": mid, "league": league, "match_date": m["utcDate"], "home_team": h_name, "away_team": a_name, "home_score": curr_h, "away_score": curr_a, "status": status, "ai_summary": ai["summary"]}).execute()
                db.table("prediction_snapshots").insert({"match_id": mid, "stage_label": stage, "minute": minute, "prob_home": ph, "prob_draw": pd_v, "prob_away": pa, "top_scores": top3}).execute()
                prev["last_ts"] = now.timestamp()
                triggered.append(f"{h_name} vs {a_name}[{stage}]")
            state_cache[mid] = prev

        return {"status": "ok", "time": now.isoformat(), "triggered": triggered}
    except Exception as e:
        return {"status": "error", "msg": str(e), "trace": traceback.format_exc().splitlines()[-3:]}



