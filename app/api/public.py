"""Anonymous, read-only endpoints for the public DFIS website."""

from datetime import datetime, timezone
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Response

from app.data.supabase_client import get_supabase_client

router = APIRouter(prefix="/api", tags=["public"])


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

    query = (
        _database()
        .table("matches")
        .select(
            "match_id,kickoff_at,status,home_score,away_score,"
            "home:teams!matches_home_team_id_fkey(team_id,canonical_name),"
            "away:teams!matches_away_team_id_fkey(team_id,canonical_name),"
            "competition:competitions(competition_id,canonical_name,season)"
        )
    )
    if from_date:
        query = query.gte("kickoff_at", from_date.astimezone(timezone.utc).isoformat())
    if to_date:
        query = query.lte("kickoff_at", to_date.astimezone(timezone.utc).isoformat())
    if status:
        query = query.eq("status", status.upper())
    result = query.order("kickoff_at").limit(limit).execute()
    response.headers["Cache-Control"] = "public, max-age=60, stale-while-revalidate=300"
    return {"items": result.data or [], "count": len(result.data or [])}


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
