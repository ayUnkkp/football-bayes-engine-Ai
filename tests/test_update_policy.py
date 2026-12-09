from datetime import date, datetime, timedelta, timezone

import pytest

from app.data.scheduling.update_policy import (
    daily_refresh_batch,
    fixtures_due_for_lineup_batch,
    is_major_match_event,
    live_poll_interval_seconds,
    major_event_fingerprint,
    pre_match_refreshes_due,
    schedule_refresh_slots,
    schedule_window_for_local_day,
)


def test_schedule_refreshes_four_times_evenly_per_local_day():
    slots = schedule_refresh_slots(date(2026, 12, 9), timezone(timedelta(hours=1)))
    assert [slot.hour for slot in slots] == [0, 6, 12, 18]
    assert all(slot.tzinfo == timezone(timedelta(hours=1)) for slot in slots)


def test_six_hour_refresh_runs_as_one_coordinated_batch():
    now = datetime(2026, 12, 9, 6, 0, tzinfo=timezone.utc)
    assert daily_refresh_batch(now) == (
        "fixtures", "historical_results", "news", "press_conferences", "injury_updates"
    )


def test_lineup_refresh_batch_includes_uncompleted_fixtures_within_50_minutes():
    now = datetime(2026, 12, 9, 18, 10, tzinfo=timezone.utc)
    kickoffs = {
        101: now + timedelta(minutes=45),
        102: now + timedelta(minutes=50),
        103: now + timedelta(minutes=51),
        104: now + timedelta(minutes=20),
    }
    assert fixtures_due_for_lineup_batch(
        now=now, kickoffs=kickoffs, completed_fixture_ids={101}
    ) == (102, 104)


def test_schedule_window_rolls_forward_with_local_calendar_day():
    now = datetime(2026, 12, 9, 16, 30, tzinfo=timezone(timedelta(hours=1)))
    start, end = schedule_window_for_local_day(now)
    assert start == datetime(2026, 12, 9, 0, 0, tzinfo=now.tzinfo)
    assert end == datetime(2026, 12, 10, 0, 0, tzinfo=now.tzinfo)


@pytest.mark.parametrize("minute", [0, 1, 45, 74.9])
def test_live_polling_is_every_15_minutes_before_final_phase(minute):
    assert live_poll_interval_seconds(minute) == 900


@pytest.mark.parametrize("minute", [75, 80, 90, 105])
def test_live_polling_is_every_minute_in_final_phase(minute):
    assert live_poll_interval_seconds(minute) == 60


def test_negative_match_minute_is_rejected():
    with pytest.raises(ValueError):
        live_poll_interval_seconds(-1)


def test_pre_match_injuries_and_lineups_are_one_time_independent_jobs():
    kickoff = datetime(2026, 12, 10, 20, 0, tzinfo=timezone.utc)
    injury_time = kickoff - timedelta(hours=20)
    assert pre_match_refreshes_due(
        now=injury_time,
        kickoff_at=kickoff,
        injury_refresh_completed=False,
        lineup_refresh_completed=False,
    ) == ("injuries",)
    lineup_time = kickoff - timedelta(minutes=40)
    assert pre_match_refreshes_due(
        now=lineup_time,
        kickoff_at=kickoff,
        injury_refresh_completed=True,
        lineup_refresh_completed=False,
    ) == ("lineups",)
    assert pre_match_refreshes_due(
        now=kickoff,
        kickoff_at=kickoff,
        injury_refresh_completed=True,
        lineup_refresh_completed=True,
    ) == ()


def test_timezone_awareness_must_match():
    with pytest.raises(ValueError):
        pre_match_refreshes_due(
            now=datetime(2026, 12, 9),
            kickoff_at=datetime(2026, 12, 10, tzinfo=timezone.utc),
            injury_refresh_completed=False,
            lineup_refresh_completed=False,
        )


def test_major_events_are_detected_and_deduplicated():
    assert is_major_match_event("Goal", "Normal Goal")
    assert is_major_match_event("Card", "Red Card")
    assert not is_major_match_event("subst", "Substitution")
    assert major_event_fingerprint(123, "Goal", 78, "Normal Goal") == (
        major_event_fingerprint(123, "goal", 78, "normal goal")
    )
