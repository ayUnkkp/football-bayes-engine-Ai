"""Provider-independent update cadence for the DFIS match calendar.

The policy plans when to fetch; provider adapters and a persistent global request
budget decide whether a fetch can actually be dispatched.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, tzinfo

SCHEDULE_REFRESHES_PER_DAY = 4
SCHEDULE_REFRESH_INTERVAL = timedelta(hours=6)
LIVE_POLL_INTERVAL_SECONDS = 15 * 60
FINAL_PHASE_POLL_INTERVAL_SECONDS = 60
FINAL_PHASE_START_MINUTE = 75
INJURY_LOOKAHEAD = timedelta(hours=24)
LINEUP_LOOKAHEAD = timedelta(minutes=50)


def schedule_refresh_slots(day: date, timezone: tzinfo | None = None) -> tuple[datetime, ...]:
    """Return four local-calendar refresh slots, evenly spaced across the day."""
    return tuple(
        datetime.combine(day, time(hour=hour), tzinfo=timezone)
        for hour in (0, 6, 12, 18)
    )


def daily_refresh_batch(now: datetime) -> tuple[str, ...]:
    """Return the coordinated six-hour refresh batch.

    All routine refresh categories run in one orchestration cycle rather than as
    independent staggered jobs. History reconciliation remains incremental.
    """
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    return ("fixtures", "historical_results", "news", "press_conferences", "injury_updates")


def schedule_window_for_local_day(now: datetime) -> tuple[datetime, datetime]:
    """Return the local day's [start, next-day-start) window for rolling fixtures."""
    start = datetime.combine(now.date(), time.min, tzinfo=now.tzinfo)
    return start, start + timedelta(days=1)


def fixtures_due_for_lineup_batch(
    *,
    now: datetime,
    kickoffs: dict[int, datetime],
    completed_fixture_ids: set[int] | None = None,
) -> tuple[int, ...]:
    """Collect all fixtures entering the 50-minute lineup window into one batch.

    The caller dispatches this returned set as one lineup-refresh cycle. A provider
    may still require one fixture-specific HTTP request per fixture.
    """
    completed = completed_fixture_ids or set()
    due: list[int] = []
    for fixture_id, kickoff_at in kickoffs.items():
        if fixture_id <= 0:
            raise ValueError("fixture ids must be positive")
        if now.tzinfo != kickoff_at.tzinfo:
            raise ValueError("now and kickoff_at must use compatible timezone awareness")
        if fixture_id not in completed and now < kickoff_at <= now + LINEUP_LOOKAHEAD:
            due.append(fixture_id)
    return tuple(sorted(due))


def live_poll_interval_seconds(elapsed_match_minutes: float) -> int:
    """Poll live fixtures every 15 minutes, then every minute from minute 75."""
    if elapsed_match_minutes < 0:
        raise ValueError("elapsed_match_minutes cannot be negative")
    if elapsed_match_minutes >= FINAL_PHASE_START_MINUTE:
        return FINAL_PHASE_POLL_INTERVAL_SECONDS
    return LIVE_POLL_INTERVAL_SECONDS


def pre_match_refreshes_due(
    *,
    now: datetime,
    kickoff_at: datetime,
    injury_refresh_completed: bool,
    lineup_refresh_completed: bool,
) -> tuple[str, ...]:
    """Return one-time pre-match refreshes whose lead-time threshold has arrived.

    Callers must mark a refresh complete only after a successful provider response.
    The injury and lineup requests are independent and are never repeated by this
    policy once their completion flags have been persisted.
    """
    if now.tzinfo != kickoff_at.tzinfo:
        raise ValueError("now and kickoff_at must use compatible timezone awareness")

    due: list[str] = []
    if not injury_refresh_completed and now >= kickoff_at - INJURY_LOOKAHEAD:
        due.append("injuries")
    if not lineup_refresh_completed and now >= kickoff_at - LINEUP_LOOKAHEAD:
        due.append("lineups")
    return tuple(due)


def is_major_match_event(event_type: str, detail: str = "") -> bool:
    """Identify important events already observed in a live-fixture response."""
    normalized = f"{event_type} {detail}".casefold()
    return any(
        marker in normalized
        for marker in ("goal", "red card", "red_card", "penalty", "own goal", "own_goal")
    )


def major_event_fingerprint(
    fixture_id: int, event_type: str, elapsed_minute: int, detail: str = ""
) -> str:
    """Create a stable deduplication key so one event updates the model only once."""
    if fixture_id <= 0 or elapsed_minute < 0:
        raise ValueError("fixture_id must be positive and elapsed_minute non-negative")
    normalized = " ".join(f"{event_type}:{detail}".casefold().split())
    return f"{fixture_id}:{elapsed_minute}:{normalized}"
