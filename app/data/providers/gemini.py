"""Server-side Gemini client for short, evidence-bounded match commentary."""

import httpx

from app.core.config import Settings


class GeminiUnavailable(RuntimeError):
    """The configured Gemini service could not produce commentary."""


def explain_prediction(settings: Settings, evidence: dict) -> str:
    """Generate a concise Chinese explanation using only persisted DFIS evidence."""
    if settings.gemini_api_key is None or not settings.gemini_api_key.get_secret_value().strip():
        raise GeminiUnavailable("Gemini is not configured on the backend.")

    prompt = (
        "你是足球数据分析解说员。仅依据下面给出的 DFIS 赛前数据，用简体中文写一段 100 到 180 字的分析。"
        "说明概率倾向、预期进球和数据的不确定性；不得把概率说成确定结果，不得补充未提供的伤停、近期战绩、新闻或阵容信息。"
        "如果数据不足，明确指出。不要给投注建议。只返回分析正文，不要标题或 Markdown。\n\n"
        f"DFIS 数据：{evidence}"
    )
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_model}:generateContent"
    )
    try:
        response = httpx.post(
            url,
            headers={"x-goog-api-key": settings.gemini_api_key.get_secret_value()},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.25, "maxOutputTokens": 280},
            },
            timeout=settings.gemini_timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        text = "".join(
            part.get("text", "")
            for part in payload["candidates"][0]["content"]["parts"]
            if isinstance(part.get("text"), str)
        ).strip()
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
        raise GeminiUnavailable("Gemini could not generate match commentary.") from exc

    if not text:
        raise GeminiUnavailable("Gemini returned empty match commentary.")
    return text[:2000]
