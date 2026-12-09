"""Shared domain enumerations."""

from enum import StrEnum


class MatchStatus(StrEnum):
    SCHEDULED = "scheduled"
    LIVE = "live"
    FINISHED = "finished"
    POSTPONED = "postponed"
    CANCELLED = "cancelled"
    ABANDONED = "abandoned"


class CompetitionType(StrEnum):
    LEAGUE = "league"
    CUP = "cup"
    INTERNATIONAL = "international"
    FRIENDLY = "friendly"
    OTHER = "other"
