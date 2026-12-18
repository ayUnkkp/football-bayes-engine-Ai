"""Manual-priority serialization for DFIS match-update work."""
import asyncio
from datetime import datetime, timedelta, timezone
from typing import Awaitable, Callable, Iterable, Mapping, TypeVar

T = TypeVar("T")


class ManualPriorityGate:
    """Serialize writes while allowing queued manual work to pre-empt future ticks.

    A running automatic operation is not cancelled. Its caller may inspect the
    manual_pending property at safe persistence boundaries and return cleanly.
    New automatic ticks are skipped while at least one manual operation waits
    or runs. asyncio.Lock preserves FIFO ordering among waiting manual jobs.
    """

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._manual_waiters = 0

    @property
    def manual_pending(self) -> bool:
        return self._manual_waiters > 0

    async def run_manual(self, operation: Callable[[], Awaitable[T]]) -> T:
        self._manual_waiters += 1
        try:
            async with self._lock:
                return await operation()
        finally:
            self._manual_waiters = max(0, self._manual_waiters - 1)

    async def run_automatic(self, operation: Callable[[], Awaitable[T]]):
        if self.manual_pending:
            return {"status": "paused_for_manual_update", "triggered_count": 0}
        if self._lock.locked():
            return {"status": "skipped", "triggered_count": 0}
        async with self._lock:
            # Close the small race between the first priority check and lock entry.
            if self.manual_pending:
                return {"status": "paused_for_manual_update", "triggered_count": 0}
            return await operation()



def select_model_refresh_batch(
    *,
    pending_ids: Iterable[str],
    event_records: Mapping[str, dict],
    state_map: Mapping[str, dict],
    attempted_at: Mapping[str, datetime],
    now_utc: datetime,
    batch_size: int = 2,
    retry_after: timedelta = timedelta(minutes=10),
):
    """Select a small kickoff-ordered batch of stale scheduled fixtures.

    Missing scoreboard rows are retained for a later tick. Fixtures that are no
    longer scheduled, have no persisted prediction, or have already kicked off
    are returned as expired so the caller can remove them from its pending set.
    """
    if batch_size <= 0:
        return [], []

    now = now_utc
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    candidates = []
    expired = []
    for match_id in sorted({str(value) for value in pending_ids if str(value)}):
        fixture = event_records.get(match_id)
        if fixture is None:
            # Scoreboard feeds can omit a competition temporarily. Keep the
            # pending ID rather than losing a stale forecast permanently.
            continue

        state = fixture.get("state") or {}
        if str(state.get("status") or "").upper() != "SCHEDULED":
            expired.append(match_id)
            continue

        previous = state_map.get(match_id) or {}
        if not previous.get("last_pred_at"):
            expired.append(match_id)
            continue
        previous_status = str(previous.get("status") or "").upper()
        if previous_status and previous_status != "SCHEDULED":
            expired.append(match_id)
            continue

        raw_kickoff = str(state.get("match_date") or "").strip()
        try:
            kickoff = datetime.fromisoformat(raw_kickoff.replace("Z", "+00:00"))
        except (TypeError, ValueError):
            expired.append(match_id)
            continue
        if kickoff.tzinfo is None:
            kickoff = kickoff.replace(tzinfo=timezone.utc)
        if kickoff <= now:
            expired.append(match_id)
            continue

        attempted = attempted_at.get(match_id)
        if attempted is not None:
            if attempted.tzinfo is None:
                attempted = attempted.replace(tzinfo=timezone.utc)
            if now - attempted < retry_after:
                continue

        candidates.append((kickoff, match_id))

    candidates.sort(key=lambda item: (item[0], item[1]))
    return [match_id for _, match_id in candidates[:batch_size]], expired
