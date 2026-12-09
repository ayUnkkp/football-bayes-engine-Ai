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
# 3. Gemini 2.5 Flash 情报修正（DFIS V1.0: 严格防重复修正，不看赔率）
# =========================================================================
def call_gemini_json(prompt: str, fallback_sum: str, mod_min: float = 0.86, mod_max: float = 1.14) -> tuple[float, float, float, str]:
    if not GEMINI_API_KEY:
        return 1.0, 1.0, 1.0, fallback_sum

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateCont
