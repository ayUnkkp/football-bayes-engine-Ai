"""Manual-priority serialization for DFIS match-update work."""
import asyncio
from typing import Awaitable, Callable, TypeVar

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
