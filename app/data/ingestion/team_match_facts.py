"""Persist normalized, auditable team-by-match inputs for future model updates."""

from __future__ import annotations

from typing import Any, Mapping

from app.data.ingestion.enrichment import extract_espn_match_data


def persist_provider_result_facts(
    db: Any, *, provider: str, provider_match_ids: list[str]
) -> int:
    """Store final scores as team-match facts without replacing richer existing data."""
    match_ids: set[str] = set()
    provider_id_by_match: dict[str, str] = {}
    for start in range(0, len(provider_match_ids), 100):
        batch = provider_match_ids[start : start + 100]
        if not batch:
            continue
        sources = (
            db.table("match_sources")
            .select("match_id,provider_match_id")
            .eq("provider", provider)
            .in_("provider_match_id", batch)
            .execute()
            .data
            or []
        )
        match_ids.update(str(row["match_id"]) for row in sources if row.get("match_id"))
        provider_id_by_match.update({
            str(row["match_id"]): str(row["provider_match_id"])
            for row in sources
            if row.get("match_id") and row.get("provider_match_id")
        })
    if not match_ids:
        return 0

    match_rows: list[dict[str, Any]] = []
    ids = list(match_ids)
    for start in range(0, len(ids), 100):
        match_rows.extend(
            db.table("matches")
            .select("match_id,competition_id,kickoff_at,home_team_id,away_team_id,home_score,away_score,status")
            .in_("match_id", ids[start : start + 100])
            .execute()
            .data
            or []
        )
    existing_rows: list[dict[str, Any]] = []
    for start in range(0, len(ids), 100):
        existing_rows.extend(
            db.table("dfis_team_match_facts")
            .select("match_id,team_id,xg_for,xg_against,statistics,field_provenance")
            .in_("match_id", ids[start : start + 100])
            .execute()
            .data
            or []
        )
    existing = {
        (str(row["match_id"]), str(row["team_id"])): row for row in existing_rows
    }
    rows: list[dict[str, Any]] = []
    for match in match_rows:
        if match.get("home_score") is None or match.get("away_score") is None:
            continue
        match_id = str(match["match_id"])
        for side, other in (("home", "away"), ("away", "home")):
            team_id = match.get(f"{side}_team_id")
            if not team_id:
                continue
            prior = existing.get((match_id, str(team_id)), {})
            provenance = dict(prior.get("field_provenance") or {})
            source = {"provider": provider}
            if provider_id_by_match.get(match_id):
                source["provider_match_id"] = provider_id_by_match[match_id]
            provenance.update({
                "goals_for": source,
                "goals_against": source,
            })
            rows.append({
                "match_id": match_id,
                "team_id": team_id,
                "competition_id": match["competition_id"],
                "kickoff_at": match["kickoff_at"],
                "side": side,
                "goals_for": match[f"{side}_score"],
                "goals_against": match[f"{other}_score"],
                "xg_for": prior.get("xg_for"),
                "xg_against": prior.get("xg_against"),
                "statistics": prior.get("statistics") or {},
                "field_provenance": provenance,
            })
    for start in range(0, len(rows), 100):
        db.table("dfis_team_match_facts").upsert(
            rows[start : start + 100], on_conflict="match_id,team_id"
        ).execute()
    return len(rows)


def persist_espn_team_facts(
    db: Any, *, match_id: str, event_id: str, summary: Mapping[str, Any]
) -> int:
    """Store one ESPN fact row per team without replacing non-null prior fields."""
    match_rows = (
        db.table("matches")
        .select("competition_id,kickoff_at,home_team_id,away_team_id,home_score,away_score")
        .eq("match_id", match_id)
        .limit(1)
        .execute()
        .data
        or []
    )
    if not match_rows:
        return 0
    match = match_rows[0]
    data = extract_espn_match_data(summary)
    stats_by_side = data.get("team_statistics", {})
    rows = []
    for side in ("home", "away"):
        team_id = match.get(f"{side}_team_id")
        if not team_id:
            continue
        other_side = "away" if side == "home" else "home"
        fields = {
            name: {"provider": "espn", "provider_match_id": str(event_id)}
            for name in stats_by_side.get(side, {})
        }
        fields.update({
            "goals_for": {"provider": "espn", "provider_match_id": str(event_id)},
            "goals_against": {"provider": "espn", "provider_match_id": str(event_id)},
        })
        if data.get(f"xg_{side}") is not None:
            fields["xg_for"] = {"provider": "espn", "provider_match_id": str(event_id)}
        if data.get(f"xg_{other_side}") is not None:
            fields["xg_against"] = {"provider": "espn", "provider_match_id": str(event_id)}
        rows.append({
            "match_id": match_id,
            "team_id": team_id,
            "competition_id": match["competition_id"],
            "kickoff_at": match["kickoff_at"],
            "side": side,
            "goals_for": match.get(f"{side}_score"),
            "goals_against": match.get(f"{other_side}_score"),
            "xg_for": data.get(f"xg_{side}"),
            "xg_against": data.get(f"xg_{other_side}"),
            "statistics": stats_by_side.get(side, {}),
            "field_provenance": fields,
        })
    for row in rows:
        existing_rows = (
            db.table("dfis_team_match_facts")
            .select("goals_for,goals_against,xg_for,xg_against,statistics,field_provenance")
            .eq("match_id", match_id)
            .eq("team_id", row["team_id"])
            .limit(1)
            .execute()
            .data
            or []
        )
        existing = existing_rows[0] if existing_rows else {}
        for field in ("goals_for", "goals_against", "xg_for", "xg_against"):
            if row[field] is None:
                row[field] = existing.get(field)
        row["statistics"] = {**(existing.get("statistics") or {}), **row["statistics"]}
        row["field_provenance"] = {**(existing.get("field_provenance") or {}), **row["field_provenance"]}
        db.table("dfis_team_match_facts").upsert(row, on_conflict="match_id,team_id").execute()
    return len(rows)


def persist_api_football_xg(
    db: Any, *, match_id: str, api_fixture_id: str, home_xg: float | None, away_xg: float | None
) -> int:
    """Fill xG gaps only; ESPN values already stored in the fact rows always win."""
    match_rows = (
        db.table("matches")
        .select("competition_id,kickoff_at,home_team_id,away_team_id,home_score,away_score")
        .eq("match_id", match_id)
        .limit(1)
        .execute()
        .data
        or []
    )
    if not match_rows:
        return 0
    match = match_rows[0]
    updated = 0
    for side, value, opposing_value in (
        ("home", home_xg, away_xg),
        ("away", away_xg, home_xg),
    ):
        team_id = match.get(f"{side}_team_id")
        if not team_id:
            continue
        existing_rows = (
            db.table("dfis_team_match_facts")
            .select("xg_for,xg_against,statistics,field_provenance")
            .eq("match_id", match_id)
            .eq("team_id", team_id)
            .limit(1)
            .execute()
            .data
            or []
        )
        existing = existing_rows[0] if existing_rows else {}
        xg_for = existing.get("xg_for") if existing.get("xg_for") is not None else value
        xg_against = existing.get("xg_against") if existing.get("xg_against") is not None else opposing_value
        if xg_for is None and xg_against is None:
            continue
        provenance = dict(existing.get("field_provenance") or {})
        if value is not None and existing.get("xg_for") is None:
            provenance["xg_for"] = {"provider": "api_football", "provider_fixture_id": api_fixture_id}
        if opposing_value is not None and existing.get("xg_against") is None:
            provenance["xg_against"] = {"provider": "api_football", "provider_fixture_id": api_fixture_id}
        db.table("dfis_team_match_facts").upsert({
            "match_id": match_id,
            "team_id": team_id,
            "competition_id": match["competition_id"],
            "kickoff_at": match["kickoff_at"],
            "side": side,
            "goals_for": match.get(f"{side}_score"),
            "goals_against": match.get("away_score" if side == "home" else "home_score"),
            "xg_for": xg_for,
            "xg_against": xg_against,
            "statistics": existing.get("statistics") or {},
            "field_provenance": provenance,
        }, on_conflict="match_id,team_id").execute()
        updated += 1
    return updated


def mark_match_collection(
    db: Any,
    *,
    match_id: str,
    provider: str,
    task: str,
    fields: list[str],
    status: str = "collected",
    error: str | None = None,
) -> None:
    """Persist collection progress so scheduled backfills continue idempotently."""
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc).isoformat()
    db.table("dfis_match_collection_state").upsert({
        "match_id": match_id,
        "provider": provider,
        "task": task,
        "status": status,
        "fields_collected": fields,
        "attempted_at": now,
        "completed_at": now if status == "collected" else None,
        "last_error": error,
    }, on_conflict="match_id,provider,task").execute()


def get_collected_match_ids(db: Any, *, provider: str, task: str) -> set[str]:
    """List completed details collection markers using PostgREST-safe paging."""
    collected: set[str] = set()
    offset = 0
    page_size = 1000
    while True:
        rows = (
            db.table("dfis_match_collection_state")
            .select("match_id")
            .eq("provider", provider)
            .eq("task", task)
            .eq("status", "collected")
            .range(offset, offset + page_size - 1)
            .execute()
            .data
            or []
        )
        collected.update(str(row["match_id"]) for row in rows if row.get("match_id"))
        if len(rows) < page_size:
            return collected
        offset += page_size


def read_history_cursor(db: Any, competition_slug: str, initial_month: str) -> str:
    rows = (
        db.table("dfis_history_sync_cursors")
        .select("next_month")
        .eq("competition_slug", competition_slug)
        .limit(1)
        .execute()
        .data
        or []
    )
    return str(rows[0]["next_month"])[:7] if rows else initial_month


def write_history_cursor(db: Any, competition_slug: str, next_month: str) -> None:
    from datetime import datetime, timezone

    db.table("dfis_history_sync_cursors").upsert({
        "competition_slug": competition_slug,
        "next_month": f"{next_month}-01",
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }, on_conflict="competition_slug").execute()
