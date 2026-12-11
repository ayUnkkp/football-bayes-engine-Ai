"""Fail-closed retention gates for detailed match data.

This module plans lifecycle transitions only. It never writes to the database or
deletes source data; a future archive job must persist and validate the receipts
before acting on a ``READY_*`` decision.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from typing import Mapping
from uuid import UUID


REQUIRED_ARCHIVE_SECTIONS = frozenset(
    {
        "canonical_match",
        "provider_provenance",
        "team_match_facts",
        "match_enrichments",
        "prediction_snapshots",
        "team_learning_events",
    }
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)


class RetentionAction(StrEnum):
    """Decision for a match's detailed rows; no action performs a mutation."""

    KEEP_DETAILED = "keep_detailed"
    BLOCKED = "blocked"
    READY_TO_COMPACT = "ready_to_compact"
    READY_TO_REDUCE_TO_SUMMARY = "ready_to_reduce_to_summary"


@dataclass(frozen=True, slots=True)
class LearningEvidence:
    """Version receipt proving both teams learned from this exact match."""

    match_id: UUID
    team_versions: Mapping[UUID, int]
    state_sha256: str

    def errors_for(self, snapshot: MatchLifecycleSnapshot) -> tuple[str, ...]:
        errors: list[str] = []
        if self.match_id != snapshot.match_id:
            errors.append("learning receipt belongs to a different match")
        for team_id in (snapshot.home_team_id, snapshot.away_team_id):
            version = self.team_versions.get(team_id)
            if version is None or version < 1:
                errors.append(f"missing positive learning version for team {team_id}")
        if not _SHA256_RE.fullmatch(self.state_sha256):
            errors.append("learning state checksum is missing or malformed")
        return tuple(errors)


@dataclass(frozen=True, slots=True)
class ArchiveVerification:
    """Evidence that a compressed archive can be restored without data loss."""

    match_id: UUID
    source_sha256: str
    restored_sha256: str
    source_record_count: int
    restored_record_count: int
    included_sections: frozenset[str]

    def errors_for(self, match_id: UUID) -> tuple[str, ...]:
        errors: list[str] = []
        if self.match_id != match_id:
            errors.append("archive receipt belongs to a different match")
        if not _SHA256_RE.fullmatch(self.source_sha256) or not _SHA256_RE.fullmatch(
            self.restored_sha256
        ):
            errors.append("archive checksum is missing or malformed")
        elif self.source_sha256.casefold() != self.restored_sha256.casefold():
            errors.append("restored archive checksum does not match the source")
        if self.source_record_count < 1 or self.restored_record_count != self.source_record_count:
            errors.append("restored archive record count does not match the source")
        missing_sections = REQUIRED_ARCHIVE_SECTIONS - self.included_sections
        if missing_sections:
            errors.append(
                "archive is missing required sections: " + ", ".join(sorted(missing_sections))
            )
        return tuple(errors)


@dataclass(frozen=True, slots=True)
class LongTermSummaryVerification:
    """Proof that a compact long-term team summary preserves learned versions."""

    team_versions: Mapping[UUID, int]
    source_sha256: str
    reconstructed_sha256: str

    def errors_for(self, snapshot: MatchLifecycleSnapshot) -> tuple[str, ...]:
        errors: list[str] = []
        if not _SHA256_RE.fullmatch(self.source_sha256) or not _SHA256_RE.fullmatch(
            self.reconstructed_sha256
        ):
            errors.append("long-term summary checksum is missing or malformed")
        elif self.source_sha256.casefold() != self.reconstructed_sha256.casefold():
            errors.append("reconstructed long-term summary checksum does not match")
        learning = snapshot.learning
        for team_id in (snapshot.home_team_id, snapshot.away_team_id):
            summary_version = self.team_versions.get(team_id)
            learned_version = learning.team_versions.get(team_id) if learning else None
            if (
                summary_version is None
                or learned_version is None
                or summary_version < learned_version
            ):
                errors.append(f"summary does not preserve the latest learning version for team {team_id}")
        return tuple(errors)


@dataclass(frozen=True, slots=True)
class MatchLifecycleSnapshot:
    """Inputs required before detailed rows can leave the hot match store."""

    match_id: UUID
    home_team_id: UUID
    away_team_id: UUID
    kickoff_at: datetime
    status: str
    detail_collection_complete: bool
    learning: LearningEvidence | None = None
    archive: ArchiveVerification | None = None
    long_term_summary: LongTermSummaryVerification | None = None
    protected_reasons: frozenset[str] = field(default_factory=frozenset)
    correction_pending: bool = False

    def __post_init__(self) -> None:
        if self.home_team_id == self.away_team_id:
            raise ValueError("home and away teams must be different")
        if self.kickoff_at.tzinfo is None or self.kickoff_at.utcoffset() is None:
            raise ValueError("kickoff_at must be timezone-aware")


@dataclass(frozen=True, slots=True)
class RetentionPolicy:
    """Default hot-detail and compressed-history windows."""

    detailed_days: int = 90
    summary_after_days: int = 730

    def __post_init__(self) -> None:
        if self.detailed_days <= 0:
            raise ValueError("detailed_days must be positive")
        if self.summary_after_days <= self.detailed_days:
            raise ValueError("summary_after_days must exceed detailed_days")


@dataclass(frozen=True, slots=True)
class RetentionDecision:
    """Auditable, non-mutating result of a lifecycle check."""

    action: RetentionAction
    reason: str


def _blocked(*reasons: str) -> RetentionDecision:
    return RetentionDecision(RetentionAction.BLOCKED, "; ".join(reasons))


def decide_match_retention(
    snapshot: MatchLifecycleSnapshot,
    *,
    now: datetime,
    policy: RetentionPolicy = RetentionPolicy(),
) -> RetentionDecision:
    """Decide whether old match details may be compacted, failing closed.

    The match must be finished and older than the detailed window. Collection,
    per-team learning versions, archive restore checks, and anomaly holds are all
    checked before returning an eligible action. Raw detail is never deleted here.
    """
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    now_utc = now.astimezone(timezone.utc)
    kickoff_utc = snapshot.kickoff_at.astimezone(timezone.utc)
    if snapshot.status.casefold().strip() != "finished" or kickoff_utc > now_utc:
        return RetentionDecision(RetentionAction.KEEP_DETAILED, "match is not confirmed finished")
    if snapshot.protected_reasons:
        reasons = ", ".join(sorted(reason for reason in snapshot.protected_reasons if reason.strip()))
        return RetentionDecision(
            RetentionAction.KEEP_DETAILED,
            "protected match remains detailed" + (f": {reasons}" if reasons else ""),
        )
    if snapshot.correction_pending:
        return RetentionDecision(RetentionAction.KEEP_DETAILED, "match correction is pending")

    age = now_utc - kickoff_utc
    if age < timedelta(days=policy.detailed_days):
        return RetentionDecision(RetentionAction.KEEP_DETAILED, "match is inside the detailed retention window")
    if not snapshot.detail_collection_complete:
        return _blocked("match detail collection is incomplete")
    if snapshot.learning is None:
        return _blocked("per-match team learning receipt is missing")
    learning_errors = snapshot.learning.errors_for(snapshot)
    if learning_errors:
        return _blocked(*learning_errors)
    if snapshot.archive is None:
        return _blocked("verified compressed archive is missing")
    archive_errors = snapshot.archive.errors_for(snapshot.match_id)
    if archive_errors:
        return _blocked(*archive_errors)

    if age < timedelta(days=policy.summary_after_days):
        return RetentionDecision(
            RetentionAction.READY_TO_COMPACT,
            "archive and both team learning versions are verified",
        )
    if snapshot.long_term_summary is None:
        return _blocked("verified long-term team summary is missing")
    summary_errors = snapshot.long_term_summary.errors_for(snapshot)
    if summary_errors:
        return _blocked(*summary_errors)
    return RetentionDecision(
        RetentionAction.READY_TO_REDUCE_TO_SUMMARY,
        "long-term summary preserves both teams' latest learning versions",
    )
