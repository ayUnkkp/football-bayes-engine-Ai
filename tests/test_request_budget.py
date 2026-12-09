from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest

from app.data.budget import (
    DailyBudgetExceeded,
    InvalidReservationState,
    MinuteBudgetExceeded,
    RequestBudgetLedger,
)


def test_daily_budget_is_shared_and_persistent(tmp_path):
    path = tmp_path / "budget.sqlite3"
    now = datetime(2026, 12, 9, 12, tzinfo=timezone.utc)
    ledger = RequestBudgetLedger(path, daily_limit=2)

    first = ledger.reserve("fixtures", now=now)
    ledger.mark_dispatched(first)
    second = ledger.reserve("live", now=now + timedelta(seconds=1))
    assert ledger.snapshot(now=now + timedelta(seconds=1)).daily_used == 2

    restarted = RequestBudgetLedger(path, daily_limit=2)
    with pytest.raises(DailyBudgetExceeded):
        restarted.reserve("news", now=now + timedelta(seconds=2))

    # A new UTC day receives a fresh daily allowance.
    next_day = restarted.reserve("fixtures", now=now + timedelta(days=1))
    assert next_day.purpose == "fixtures"
    restarted.release(second)


def test_release_only_refunds_undispatched_reservations(tmp_path):
    ledger = RequestBudgetLedger(tmp_path / "budget.sqlite3", daily_limit=2)
    now = datetime(2026, 12, 9, tzinfo=timezone.utc)
    reservation = ledger.reserve("lineups", now=now)
    ledger.release(reservation)
    assert ledger.snapshot(now=now).daily_used == 0

    with pytest.raises(InvalidReservationState):
        ledger.mark_dispatched(reservation)

    dispatched = ledger.reserve("live", now=now)
    ledger.mark_dispatched(dispatched)
    with pytest.raises(InvalidReservationState):
        ledger.release(dispatched)
    assert ledger.snapshot(now=now).daily_used == 1


def test_minute_limit_uses_rolling_window(tmp_path):
    ledger = RequestBudgetLedger(
        tmp_path / "budget.sqlite3", daily_limit=10, minute_limit=2
    )
    now = datetime(2026, 12, 9, 12, tzinfo=timezone.utc)
    ledger.reserve("fixtures", now=now)
    ledger.reserve("news", now=now + timedelta(seconds=20))
    with pytest.raises(MinuteBudgetExceeded):
        ledger.reserve("lineups", now=now + timedelta(seconds=30))

    ledger.reserve("lineups", now=now + timedelta(seconds=61))
    assert ledger.snapshot(now=now + timedelta(seconds=61)).minute_used == 1


def test_concurrent_reservations_never_exceed_daily_limit(tmp_path):
    ledger = RequestBudgetLedger(tmp_path / "budget.sqlite3", daily_limit=5)
    now = datetime(2026, 12, 9, 12, tzinfo=timezone.utc)

    def reserve_one(index):
        try:
            ledger.reserve(f"job-{index}", now=now)
            return True
        except DailyBudgetExceeded:
            return False

    with ThreadPoolExecutor(max_workers=12) as pool:
        outcomes = list(pool.map(reserve_one, range(12)))

    assert sum(outcomes) == 5
    assert ledger.snapshot(now=now).daily_used == 5


def test_naive_datetime_is_rejected(tmp_path):
    ledger = RequestBudgetLedger(tmp_path / "budget.sqlite3")
    with pytest.raises(ValueError, match="timezone-aware"):
        ledger.reserve("fixtures", now=datetime(2026, 12, 9))
