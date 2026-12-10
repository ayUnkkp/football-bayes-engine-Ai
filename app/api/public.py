"""Anonymous, read-only endpoints for the public DFIS website."""

import logging
from datetime import datetime, timezone
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Response

from app.data.supabase_client import get_supabase_client
from app.data.providers.gemini import GeminiUnavailable, explain_prediction
from app.core.config import get_settings

router = APIRouter(prefix="/api", tags=["public"])
logger = logging.getLogger(__name__)


def _database():
    try:
        return get_supabase_client()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail="DFIS data service is not configured yet.",
        ) from exc


@router.get("/fixtures")
def list_fixtures(
    response: Response,
    from_date: datetime | None = None,
    to_date: datetime | None = None,
    status: str | None = None,
    limit: int = Query(default=100, ge=1, le=200),
):
    """List canonical fixtures; this endpoint never calls the football provider."""
    if from_date and from_date.tzinfo is None:
        raise HTTPException(status_code=422, detail="from_date must include a timezone")
    if to_date and to_date.tzinfo is None:
        raise HTTPException(status_code=422, detail="to_date must include a timezone")
    if from_date and to_date and from_date > to_date:
        raise HTTPException(status_code=422, detail="from_date must not exceed to_date")

    database = _database()
    try:
        query = database.table("matches").select(
            "match_id,kickoff_at,status,home_score,away_score,home_team_id,away_team_id,competition_id"
        )
        if from_date:
            query = query.gte("kickoff_at", from_date.astimezone(timezone.utc).isoformat())
        if to_date:
            query = query.lte("kickoff_at", to_date.astimezone(timezone.utc).isoformat())
        if status:
            query = query.eq("status", status.lower())
        result = query.order("kickoff_at").limit(limit).execute()
        matches = result.data or []
        team_ids = list({
            team_id
            for item in matches
            for team_id in (item.get("home_team_id"), item.get("away_team_id"))
            if team_id
        })
        competition_ids = list({item["competition_id"] for item in matches if item.get("competition_id")})
        teams = (
            database.table("teams").select("team_id,canonical_name").in_("team_id", team_ids).execute().data
            if team_ids else []
        )
        competitions = (
            database.table("competitions")
            .select("competition_id,canonical_name,season")
            .in_("competition_id", competition_ids)
            .execute()
            .data
            if competition_ids else []
        )
        source_rows = (
            database.table("competition_sources")
            .select("competition_id,provider,last_synced_at")
            .in_("competition_id", competition_ids)
            .execute()
            .data
            if competition_ids else []
        )
    except Exception as exc:
        logger.exception("Could not read canonical fixtures from Supabase")
        raise HTTPException(
            status_code=503,
            detail="Fixture database query failed. Check canonical table columns and Supabase schema.",
        ) from exc

    team_by_id = {str(item["team_id"]): item for item in (teams or [])}
    competition_by_id = {str(item["competition_id"]): item for item in (competitions or [])}
    source_by_competition = {}
    for source in source_rows or []:
        key = str(source.get("competition_id"))
        current = source_by_competition.get(key)
        if current is None or str(source.get("last_synced_at") or "") > str(current.get("last_synced_at") or ""):
            source_by_competition[key] = source
    items = []
    for item in matches:
        row = dict(item)
        row["home"] = team_by_id.get(str(item.get("home_team_id")))
        row["away"] = team_by_id.get(str(item.get("away_team_id")))
        row["competition"] = competition_by_id.get(str(item.get("competition_id")))
        source = source_by_competition.get(str(item.get("competition_id")))
        row["source"] = source.get("provider") if source else None
        row["source_updated_at"] = source.get("last_synced_at") if source else None
        row.pop("home_team_id", None)
        row.pop("away_team_id", None)
        row.pop("competition_id", None)
        items.append(row)
    response.headers["Cache-Control"] = "public, max-age=60, stale-while-revalidate=300"
    source_sync_times = [item["source_updated_at"] for item in items if item.get("source_updated_at")]
    return {
        "items": items,
        "count": len(items),
        "last_source_sync_at": max(source_sync_times) if source_sync_times else None,
    }


@router.get("/matches/{match_id}/prediction")
def get_match_prediction(match_id: UUID, response: Response):
    """Return the latest persisted prediction snapshot for a canonical match."""
    _database().table("matches").select("match_id").eq("match_id", str(match_id)).limit(1).execute()
    result = (
        _database()
        .table("dfis_prediction_snapshots")
        .select("*")
        .eq("match_id", str(match_id))
        .order("created_at", desc=True)
        .limit(1)
        .execute()
    )
    if not result.data:
        raise HTTPException(status_code=404, detail="No prediction is available for this match yet.")
    response.headers["Cache-Control"] = "public, max-age=30, stale-while-revalidate=120"
    return result.data[0]


@router.get("/matches/{match_id}/insight")
def get_match_insight(match_id: UUID, response: Response):
    """Return cached Gemini commentary, generating it once per stored prediction."""
    database = _database()
    match_result = (
        database.table("matches")
        .select(
            "match_id,kickoff_at,status,home_team_id,away_team_id,home:teams!matches_home_team_id_fkey(canonical_name),"
            "away:teams!matches_away_team_id_fkey(canonical_name),"
            "competition:competitions(canonical_name,season)"
        )
        .eq("match_id", str(match_id))
        .limit(1)
        .execute()
    )
    if not match_result.data:
        raise HTTPException(status_code=404, detail="Match not found.")
    prediction_result = (
        database.table("dfis_prediction_snapshots")
        .select("id,prob_home,prob_draw,prob_away,lambda_home,lambda_away,model_version,created_at")
        .eq("match_id", str(match_id))
        .order("created_at", desc=True)
        .limit(1)
        .execute()
    )
    if not prediction_result.data:
        raise HTTPException(status_code=404, detail="No prediction is available for this match yet.")

    prediction = prediction_result.data[0]
    snapshot_id = prediction["id"]
    existing = (
        database.table("dfis_match_insights")
        .select("status,insight,model,created_at")
        .eq("prediction_snapshot_id", snapshot_id)
        .limit(1)
        .execute()
    )
    if existing.data:
        response.headers["Cache-Control"] = "no-store"
        return existing.data[0]

    settings = get_settings()
    if settings.gemini_api_key is None or not settings.gemini_api_key.get_secret_value().strip():
        raise HTTPException(status_code=503, detail="AI commentary is not configured on the backend yet.")

    match = match_result.data[0]
    evidence = {
        "home_team": (match.get("home") or {}).get("canonical_name"),
        "away_team": (match.get("away") or {}).get("canonical_name"),
        "competition": (match.get("competition") or {}).get("canonical_name"),
        "season": (match.get("competition") or {}).get("season"),
        "kickoff_at": match.get("kickoff_at"),
        "prediction_model": prediction.get("model_version"),
        "home_win_probability": prediction.get("prob_home"),
        "draw_probability": prediction.get("prob_draw"),
        "away_win_probability": prediction.get("prob_away"),
        "expected_home_goals": prediction.get("lambda_home"),
        "expected_away_goals": prediction.get("lambda_away"),
    }
    for side in ("home", "away"):
        team_id = match_result.data[0].get(f"{side}_team_id")
        if team_id:
            strength = (
                database.table("dfis_team_strength_states")
                .select("attack_rating,defense_rating,matches_observed")
                .eq("team_id", team_id)
                .order("updated_at", desc=True)
                .limit(1)
                .execute()
            )
            if strength.data:
                evidence[f"{side}_team_strength"] = strength.data[0]

    try:
        database.table("dfis_match_insights").insert({
            "prediction_snapshot_id": snapshot_id,
            "status": "pending",
            "model": settings.gemini_model,
        }).execute()
    except Exception:
        # Unique prediction_snapshot_id makes concurrent requests converge on one row.
        raced = (
            database.table("dfis_match_insights")
            .select("status,insight,model,created_at")
            .eq("prediction_snapshot_id", snapshot_id)
            .limit(1)
            .execute()
        )
        if raced.data:
            response.headers["Cache-Control"] = "no-store"
            return raced.data[0]
        raise HTTPException(status_code=503, detail="AI commentary could not be queued.")

    try:
        insight = explain_prediction(settings, evidence)
    except GeminiUnavailable as exc:
        database.table("dfis_match_insights").update({"status": "failed"}).eq(
            "prediction_snapshot_id", snapshot_id
        ).execute()
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    result = (
        database.table("dfis_match_insights")
        .update({"status": "ready", "insight": insight})
        .eq("prediction_snapshot_id", snapshot_id)
        .execute()
    )
    response.headers["Cache-Control"] = "public, max-age=300, stale-while-revalidate=900"
    if result.data:
        return result.data[0]
    return {"status": "ready", "insight": insight, "model": settings.gemini_model}


@router.get("/teams/{team_id}/strength")
def get_team_strength(team_id: UUID, response: Response):
    """Return the latest persisted dynamic attack/defence state for a team."""
    result = (
        _database()
        .table("dfis_team_strength_states")
        .select("*")
        .eq("team_id", str(team_id))
        .order("updated_at", desc=True)
        .limit(1)
        .execute()
    )
    if not result.data:
        raise HTTPException(status_code=404, detail="No team strength state is available yet.")
    response.headers["Cache-Control"] = "public, max-age=60, stale-while-revalidate=300"
    return result.data[0]
