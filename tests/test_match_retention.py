"""Fail-closed lifecycle gates for detailed match data."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from app.data.lifecycle.retention import (
    REQUIRED_ARCHIVE_SECTIONS,
    ArchiveVerification,
    LearningEvidence,
    LongTermSummaryVerification,
    MatchLifecycleSnapshot,
    RetentionAction,
    RetentionPolicy,
    decide_match_retention,
)


NOW = datetime(2026, 12, 11, tzinfo=timezone.utc)
HASH = "a" * 64


def make_snapshot(*, age_days: int = 120) -> MatchLifecycleSnapshot:
    match_id, home_id, away_id = uuid4(), uuid4(), uuid4()
    learning = LearningEvidence(
        match_id=match_id,
        team_versions={home_id: 7, away_id: 12},
        state_sha256=HASH,
    )
    archive = ArchiveVerification(
        match_id=match_id,
        source_sha256=HASH,
        restored_sha256=HASH,
        source_record_count=8,
        restored_record_count=8,
        included_sections=REQUIRED_ARCHIVE_SECTIONS,
    )
    return MatchLifecycleSnapshot(
        match_id=match_id,
        home_team_id=home_id,
        away_team_id=away_id,
        kickoff_at=NOW - timedelta(days=age_days),
        status="finished",
        detail_collection_complete=True,
        learning=learning,
        archive=archive,
    )


def test_recent_or_unfinished_match_keeps_detailed_rows() -> None:
    recent = make_snapshot(age_days=30)
    unfinished = replace(recent, kickoff_at=NOW - timedelta(days=120), status="live")

    assert decide_match_retention(recent, now=NOW).action is RetentionAction.KEEP_DETAILED
    assert decide_match_retention(unfinished, now=NOW).action is RetentionAction.KEEP_DETAILED


def test_anomaly_or_pending_correction_protects_old_match() -> None:
    old = make_snapshot()

    anomaly = replace(old, protected_reasons=frozenset({"extreme_model_error"}))
    correction = replace(old, correction_pending=True)

    assert "extreme_model_error" in decide_match_retention(anomaly, now=NOW).reason
    assert decide_match_retention(anomaly, now=NOW).action is RetentionAction.KEEP_DETAILED
    assert "correction" in decide_match_retention(correction, now=NOW).reason


def test_incomplete_collection_or_learning_blocks_compaction() -> None:
    old = make_snapshot()
    incomplete = replace(old, detail_collection_complete=False)
    no_receipt = replace(old, learning=None)
    one_team_missing = replace(
        old,
        learning=replace(old.learning, team_versions={old.home_team_id: 7}),
    )

    assert decide_match_retention(incomplete, now=NOW).action is RetentionAction.BLOCKED
    assert "learning receipt" in decide_match_retention(no_receipt, now=NOW).reason
    assert "learning version" in decide_match_retention(one_team_missing, now=NOW).reason


@pytest.mark.parametrize(
    ("archive_change", "expected_reason"),
    [
        ({"restored_sha256": "b" * 64}, "checksum does not match"),
        ({"restored_record_count": 7}, "record count does not match"),
        ({"included_sections": frozenset({"canonical_match"})}, "missing required sections"),
    ],
)
def test_unverified_archive_blocks_compaction(archive_change, expected_reason) -> None:
    old = make_snapshot()
    archive = replace(old.archive, **archive_change)

    decision = decide_match_retention(replace(old, archive=archive), now=NOW)

    assert decision.action is RetentionAction.BLOCKED
    assert expected_reason in decision.reason


def test_verified_archive_and_learning_versions_allow_compaction() -> None:
    decision = decide_match_retention(make_snapshot(age_days=400), now=NOW)

    assert decision.action is RetentionAction.READY_TO_COMPACT


def test_older_than_summary_window_requires_verified_team_summary() -> None:
    old = make_snapshot(age_days=900)
    assert decide_match_retention(old, now=NOW).action is RetentionAction.BLOCKED

    summary = LongTermSummaryVerification(
        team_versions=old.learning.team_versions,
        source_sha256=HASH,
        reconstructed_sha256=HASH,
    )
    decision = decide_match_retention(replace(old, long_term_summary=summary), now=NOW)

    assert decision.action is RetentionAction.READY_TO_REDUCE_TO_SUMMARY


def test_summary_cannot_drop_a_team_learning_version() -> None:
    old = make_snapshot(age_days=900)
    summary = LongTermSummaryVerification(
        team_versions={old.home_team_id: 6, old.away_team_id: 12},
        source_sha256=HASH,
        reconstructed_sha256=HASH,
    )

    decision = decide_match_retention(replace(old, long_term_summary=summary), now=NOW)

    assert decision.action is RetentionAction.BLOCKED
    assert "latest learning version" in decision.reason


def test_policy_and_decision_times_must_be_valid() -> None:
    with pytest.raises(ValueError, match="summary_after_days"):
        RetentionPolicy(detailed_days=730, summary_after_days=90)
    with pytest.raises(ValueError, match="timezone-aware"):
        decide_match_retention(make_snapshot(), now=datetime(2026, 12, 11))
    with pytest.raises(ValueError, match="different"):
        MatchLifecycleSnapshot(
            match_id=uuid4(),
            home_team_id=(team_id := uuid4()),
            away_team_id=team_id,
            kickoff_at=NOW,
            status="finished",
            detail_collection_complete=True,
        )
