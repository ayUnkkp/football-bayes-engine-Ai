"""Safe retention decisions for match data."""

from app.data.lifecycle.retention import (
    ArchiveVerification,
    LearningEvidence,
    LongTermSummaryVerification,
    MatchLifecycleSnapshot,
    RetentionAction,
    RetentionDecision,
    RetentionPolicy,
    decide_match_retention,
)

__all__ = [
    "ArchiveVerification",
    "LearningEvidence",
    "LongTermSummaryVerification",
    "MatchLifecycleSnapshot",
    "RetentionAction",
    "RetentionDecision",
    "RetentionPolicy",
    "decide_match_retention",
]
