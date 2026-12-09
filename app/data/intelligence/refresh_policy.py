"""Policies for refreshing historical evidence and football news.

News is discovered repeatedly, but facts are deduplicated and source quality is
preserved. Historical match records are incrementally reconciled, not re-downloaded
in full on every scheduler tick.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from enum import StrEnum


class NewsCategory(StrEnum):
    OFFICIAL_CLUB = "official_club"
    PRESS_CONFERENCE = "press_conference"
    INJURY_UPDATE = "injury_update"
    PLAYER_INTERVIEW = "player_interview"
    TRANSFER = "transfer"
    MATCH_REPORT = "match_report"
    OTHER = "other"


class EvidenceStatus(StrEnum):
    OFFICIAL = "official"
    REPUTABLE_MEDIA = "reputable_media"
    UNVERIFIED = "unverified"
    REJECTED = "rejected"


NEWS_SCAN_INTERVAL = timedelta(hours=6)
PRE_MATCH_NEWS_LOOKAHEAD = timedelta(hours=48)
HISTORICAL_RECONCILIATION_INTERVAL = timedelta(days=1)


def news_scan_due(*, now: datetime, last_scan_at: datetime | None) -> bool:
    """Scan news on every six-hour cycle, or immediately on first run."""
    if last_scan_at is None:
        return True
    if now.tzinfo != last_scan_at.tzinfo:
        raise ValueError("now and last_scan_at must use compatible timezone awareness")
    return now - last_scan_at >= NEWS_SCAN_INTERVAL


def press_conference_scan_due(*, now: datetime, kickoff_at: datetime) -> bool:
    """Prioritize press-conference/news checks in the 48 hours before kickoff."""
    if now.tzinfo != kickoff_at.tzinfo:
        raise ValueError("now and kickoff_at must use compatible timezone awareness")
    return kickoff_at - PRE_MATCH_NEWS_LOOKAHEAD <= now < kickoff_at


def historical_reconciliation_due(
    *, now: datetime, last_reconciled_at: datetime | None, has_new_finished_matches: bool
) -> bool:
    """Reconcile completed-match history incrementally, never full-refresh by default."""
    if has_new_finished_matches:
        return True
    if last_reconciled_at is None:
        return True
    if now.tzinfo != last_reconciled_at.tzinfo:
        raise ValueError("now and last_reconciled_at must use compatible timezone awareness")
    return now - last_reconciled_at >= HISTORICAL_RECONCILIATION_INTERVAL


def evidence_can_affect_prediction(
    *, category: NewsCategory, status: EvidenceStatus, published_at: datetime,
    kickoff_at: datetime, already_processed: bool,
) -> bool:
    """Only new, timely, credible, match-relevant evidence may trigger recalculation."""
    if already_processed or status in {EvidenceStatus.UNVERIFIED, EvidenceStatus.REJECTED}:
        return False
    if published_at.tzinfo != kickoff_at.tzinfo:
        raise ValueError("published_at and kickoff_at must use compatible timezone awareness")
    if published_at > kickoff_at:
        return False
    if category in {
        NewsCategory.OFFICIAL_CLUB,
        NewsCategory.PRESS_CONFERENCE,
        NewsCategory.INJURY_UPDATE,
        NewsCategory.PLAYER_INTERVIEW,
    }:
        return status in {EvidenceStatus.OFFICIAL, EvidenceStatus.REPUTABLE_MEDIA}
    return False
