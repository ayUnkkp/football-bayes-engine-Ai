from datetime import datetime, timedelta, timezone

import pytest

from app.data.intelligence.refresh_policy import (
    EvidenceStatus,
    NewsCategory,
    evidence_can_affect_prediction,
    historical_reconciliation_due,
    news_scan_due,
    press_conference_scan_due,
)

UTC = timezone.utc


def test_news_is_scanned_on_six_hour_cycle():
    now = datetime(2026, 12, 9, 12, tzinfo=UTC)
    assert news_scan_due(now=now, last_scan_at=None)
    assert news_scan_due(now=now, last_scan_at=now - timedelta(hours=6))
    assert not news_scan_due(now=now, last_scan_at=now - timedelta(hours=5, minutes=59))


def test_press_conference_scan_is_prioritized_within_48_hours_before_kickoff():
    kickoff = datetime(2026, 12, 11, 20, tzinfo=UTC)
    assert press_conference_scan_due(now=kickoff - timedelta(hours=24), kickoff_at=kickoff)
    assert not press_conference_scan_due(now=kickoff - timedelta(days=3), kickoff_at=kickoff)
    assert not press_conference_scan_due(now=kickoff, kickoff_at=kickoff)


def test_history_reconciliation_is_incremental_and_new_results_trigger_it():
    now = datetime(2026, 12, 9, 12, tzinfo=UTC)
    assert historical_reconciliation_due(
        now=now, last_reconciled_at=now - timedelta(minutes=10),
        has_new_finished_matches=True,
    )
    assert not historical_reconciliation_due(
        now=now, last_reconciled_at=now - timedelta(hours=12),
        has_new_finished_matches=False,
    )
    assert historical_reconciliation_due(
        now=now, last_reconciled_at=now - timedelta(days=1),
        has_new_finished_matches=False,
    )


def test_official_press_conference_can_trigger_prediction_refresh_once():
    kickoff = datetime(2026, 12, 10, 20, tzinfo=UTC)
    published = kickoff - timedelta(hours=5)
    assert evidence_can_affect_prediction(
        category=NewsCategory.PRESS_CONFERENCE,
        status=EvidenceStatus.OFFICIAL,
        published_at=published,
        kickoff_at=kickoff,
        already_processed=False,
    )
    assert not evidence_can_affect_prediction(
        category=NewsCategory.PRESS_CONFERENCE,
        status=EvidenceStatus.OFFICIAL,
        published_at=published,
        kickoff_at=kickoff,
        already_processed=True,
    )


def test_unverified_rumor_and_post_kickoff_news_never_change_pre_match_forecast():
    kickoff = datetime(2026, 12, 10, 20, tzinfo=UTC)
    assert not evidence_can_affect_prediction(
        category=NewsCategory.INJURY_UPDATE,
        status=EvidenceStatus.UNVERIFIED,
        published_at=kickoff - timedelta(hours=1),
        kickoff_at=kickoff,
        already_processed=False,
    )
    assert not evidence_can_affect_prediction(
        category=NewsCategory.PRESS_CONFERENCE,
        status=EvidenceStatus.OFFICIAL,
        published_at=kickoff + timedelta(minutes=1),
        kickoff_at=kickoff,
        already_processed=False,
    )


def test_unrelated_transfer_news_does_not_change_this_match_forecast():
    kickoff = datetime(2026, 12, 10, 20, tzinfo=UTC)
    assert not evidence_can_affect_prediction(
        category=NewsCategory.TRANSFER,
        status=EvidenceStatus.REPUTABLE_MEDIA,
        published_at=kickoff - timedelta(hours=1),
        kickoff_at=kickoff,
        already_processed=False,
    )


def test_mismatched_timezone_awareness_is_rejected():
    with pytest.raises(ValueError):
        news_scan_due(
            now=datetime(2026, 12, 9, 12),
            last_scan_at=datetime(2026, 12, 9, 6, tzinfo=UTC),
        )
