"""Persistent, process-safe request budget ledger.

Reservations are written before a provider call. Mark a reservation dispatched
immediately before sending the HTTP request; dispatched requests remain charged
even if the network call fails, because the provider may still count them.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4


class RequestBudgetError(RuntimeError):
    """Base error for request-budget failures."""


class DailyBudgetExceeded(RequestBudgetError):
    """The UTC daily request budget has been exhausted."""


class MinuteBudgetExceeded(RequestBudgetError):
    """The provider's per-minute request limit has been reached."""


class InvalidReservationState(RequestBudgetError):
    """A reservation cannot transition from its current state."""


@dataclass(frozen=True, slots=True)
class BudgetSnapshot:
    utc_day: str
    daily_limit: int
    daily_used: int
    minute_limit: int | None
    minute_used: int


@dataclass(frozen=True, slots=True)
class RequestReservation:
    reservation_id: str
    purpose: str
    reserved_at: datetime


class RequestBudgetLedger:
    """SQLite-backed global budget shared by all DFIS request producers.

    SQLite's IMMEDIATE transaction serializes concurrent reservations across
    threads and processes. The daily window resets at 00:00 UTC, matching the
    provider's quota accounting rather than the user's local timezone.
    """

    def __init__(
        self,
        database_path: str | Path,
        *,
        daily_limit: int = 100,
        minute_limit: int | None = None,
    ) -> None:
        if daily_limit <= 0:
            raise ValueError("daily_limit must be positive")
        if minute_limit is not None and minute_limit <= 0:
            raise ValueError("minute_limit must be positive when provided")
        self.database_path = str(database_path)
        if self.database_path == ":memory:":
            raise ValueError("A persistent file path is required for the shared budget ledger.")
        self.daily_limit = daily_limit
        self.minute_limit = minute_limit
        if self.database_path != ":memory:":
            Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30, isolation_level=None)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with closing(self._connect()) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS api_request_reservations (
                    reservation_id TEXT PRIMARY KEY,
                    purpose TEXT NOT NULL,
                    reserved_at REAL NOT NULL,
                    utc_day TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN
                        ('reserved', 'dispatched', 'released'))
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_api_budget_day_status
                ON api_request_reservations (utc_day, status)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_api_budget_time_status
                ON api_request_reservations (reserved_at, status)
                """
            )

    @staticmethod
    def _utc_now(now: datetime | None) -> datetime:
        value = now or datetime.now(timezone.utc)
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("now must be timezone-aware")
        return value.astimezone(timezone.utc)

    def reserve(
        self, purpose: str, *, now: datetime | None = None
    ) -> RequestReservation:
        """Atomically reserve one request slot before dispatch."""
        if not purpose.strip():
            raise ValueError("purpose must not be empty")
        instant = self._utc_now(now)
        timestamp = instant.timestamp()
        utc_day = instant.date().isoformat()
        reservation_id = str(uuid4())

        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            daily = connection.execute(
                """
                SELECT COUNT(*) AS used
                FROM api_request_reservations
                WHERE utc_day = ? AND status IN ('reserved', 'dispatched')
                """,
                (utc_day,),
            ).fetchone()["used"]
            if daily >= self.daily_limit:
                connection.rollback()
                raise DailyBudgetExceeded(
                    f"Daily API budget exhausted ({daily}/{self.daily_limit}, UTC)."
                )

            if self.minute_limit is not None:
                minute = connection.execute(
                    """
                    SELECT COUNT(*) AS used
                    FROM api_request_reservations
                    WHERE reserved_at > ? AND reserved_at <= ?
                      AND status IN ('reserved', 'dispatched')
                    """,
                    (timestamp - 60, timestamp),
                ).fetchone()["used"]
                if minute >= self.minute_limit:
                    connection.rollback()
                    raise MinuteBudgetExceeded(
                        f"Per-minute API limit reached ({minute}/{self.minute_limit})."
                    )

            connection.execute(
                """
                INSERT INTO api_request_reservations
                    (reservation_id, purpose, reserved_at, utc_day, status)
                VALUES (?, ?, ?, ?, 'reserved')
                """,
                (reservation_id, purpose.strip(), timestamp, utc_day),
            )
            connection.commit()

        return RequestReservation(reservation_id, purpose.strip(), instant)

    def mark_dispatched(self, reservation: RequestReservation) -> None:
        """Mark that the provider request is about to be sent."""
        self._transition(reservation.reservation_id, "reserved", "dispatched")

    def release(self, reservation: RequestReservation) -> None:
        """Release a slot only when no provider request was sent."""
        self._transition(reservation.reservation_id, "reserved", "released")

    def _transition(self, reservation_id: str, expected: str, target: str) -> None:
        with closing(self._connect()) as connection:
            cursor = connection.execute(
                """
                UPDATE api_request_reservations
                SET status = ?
                WHERE reservation_id = ? AND status = ?
                """,
                (target, reservation_id, expected),
            )
            if cursor.rowcount != 1:
                raise InvalidReservationState(
                    f"Reservation {reservation_id} is missing or not {expected}."
                )

    def snapshot(self, *, now: datetime | None = None) -> BudgetSnapshot:
        """Return current UTC-day and rolling 60-second usage."""
        instant = self._utc_now(now)
        timestamp = instant.timestamp()
        utc_day = instant.date().isoformat()
        with closing(self._connect()) as connection:
            daily = connection.execute(
                """
                SELECT COUNT(*) AS used
                FROM api_request_reservations
                WHERE utc_day = ? AND status IN ('reserved', 'dispatched')
                """,
                (utc_day,),
            ).fetchone()["used"]
            minute = connection.execute(
                """
                SELECT COUNT(*) AS used
                FROM api_request_reservations
                WHERE reserved_at > ? AND reserved_at <= ?
                  AND status IN ('reserved', 'dispatched')
                """,
                (timestamp - 60, timestamp),
            ).fetchone()["used"]
        return BudgetSnapshot(
            utc_day=utc_day,
            daily_limit=self.daily_limit,
            daily_used=daily,
            minute_limit=self.minute_limit,
            minute_used=minute,
        )
