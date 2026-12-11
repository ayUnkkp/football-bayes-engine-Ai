"""Apply finished-match facts to persistent team learning profiles."""

from __future__ import annotations

import logging
from typing import Any

from app.core.config import Settings, get_settings
from app.data.supabase_client import create_supabase_client

logger = logging.getLogger("dfis.learning")
DEFAULT_BATCH_SIZE = 40


def learn_completed_matches(
    settings: Settings | None = None,
    *,
    db: Any | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, int]:
    """Ask Postgres to apply one bounded, atomic, idempotent learning batch."""
    if not 1 <= batch_size <= 200:
        raise ValueError("batch_size must be between 1 and 200")
    database = db or create_supabase_client(settings or get_settings())
    response = database.rpc(
        "dfis_learn_completed_matches", {"p_limit": batch_size}
    ).execute()
    result = response.data
    if isinstance(result, list) and result:
        result = result[0]
    if not isinstance(result, dict):
        raise RuntimeError("Team learning RPC returned an invalid summary")
    summary = {
        "applied": int(result.get("applied", 0)),
        "skipped_invalid": int(result.get("skipped_invalid", 0)),
        "remaining": int(result.get("remaining", 0)),
    }
    logger.info(
        "Team learning batch applied=%s skipped_invalid=%s remaining=%s",
        summary["applied"], summary["skipped_invalid"], summary["remaining"],
    )
    return summary
