"""Secret-protected HTTP triggers for external schedulers such as cron-job.org."""

from __future__ import annotations

import asyncio
import hmac
import logging

from fastapi import APIRouter, BackgroundTasks, Header, HTTPException, status

from app.core.config import get_settings
from app.jobs.sync_fixtures import run_sync

router = APIRouter(prefix="/api/internal/cron", tags=["internal cron"])
logger = logging.getLogger(__name__)
_schedule_lock = asyncio.Lock()


async def _run_schedule_and_release() -> None:
    try:
        await run_sync("schedule")
    except Exception:
        logger.exception("External schedule trigger failed")
    finally:
        _schedule_lock.release()


@router.post("/sync-fixtures", status_code=status.HTTP_202_ACCEPTED)
async def trigger_fixture_sync(
    background_tasks: BackgroundTasks,
    authorization: str | None = Header(default=None),
):
    """Accept one authenticated schedule run and execute it in the backend."""
    configured = get_settings()
    secret = configured.cron_trigger_secret
    if secret is None or not secret.get_secret_value().strip():
        raise HTTPException(status_code=503, detail="Scheduled trigger is not configured.")
    expected = f"Bearer {secret.get_secret_value()}"
    if authorization is None or not hmac.compare_digest(authorization, expected):
        raise HTTPException(status_code=401, detail="Unauthorized.")
    if _schedule_lock.locked():
        raise HTTPException(status_code=409, detail="A schedule run is already in progress.")
    await _schedule_lock.acquire()
    background_tasks.add_task(_run_schedule_and_release)
    return {"status": "accepted", "job": "fixture-history-sync"}
