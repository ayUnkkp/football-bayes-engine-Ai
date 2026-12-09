"""Validated, provider-independent football entities."""

from datetime import datetime, timezone
from typing import Self
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.domain.enums import CompetitionType, MatchStatus


class DomainModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Team(DomainModel):
    team_id: UUID = Field(default_factory=uuid4)
    canonical_name: str = Field(min_length=1, max_length=120)
    country: str | None = Field(default=None, max_length=80)


class TeamAlias(DomainModel):
    team_id: UUID
    alias: str = Field(min_length=1, max_length=120)
    normalized_alias: str = Field(min_length=1, max_length=120)
    source: str = Field(min_length=1, max_length=80)


class Competition(DomainModel):
    competition_id: UUID = Field(default_factory=uuid4)
    canonical_name: str = Field(min_length=1, max_length=160)
    season: str = Field(min_length=4, max_length=20)
    competition_type: CompetitionType = CompetitionType.OTHER


class Match(DomainModel):
    match_id: UUID = Field(default_factory=uuid4)
    competition_id: UUID
    kickoff_at: datetime
    home_team_id: UUID
    away_team_id: UUID
    home_score: int | None = Field(default=None, ge=0)
    away_score: int | None = Field(default=None, ge=0)
    status: MatchStatus = MatchStatus.SCHEDULED

    @field_validator("kickoff_at")
    @classmethod
    def kickoff_must_be_timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("kickoff_at must include a timezone")
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def validate_match(self) -> Self:
        if self.home_team_id == self.away_team_id:
            raise ValueError("home_team_id and away_team_id must be different")
        has_home_score = self.home_score is not None
        has_away_score = self.away_score is not None
        if has_home_score != has_away_score:
            raise ValueError("home_score and away_score must both be set or both be null")
        if self.status == MatchStatus.FINISHED and not has_home_score:
            raise ValueError("finished matches must have both scores")
        return self


class MatchSource(DomainModel):
    match_id: UUID
    provider: str = Field(min_length=1, max_length=80)
    provider_match_id: str = Field(min_length=1, max_length=160)
    raw_competition_name: str | None = Field(default=None, max_length=160)
    raw_home_team: str = Field(min_length=1, max_length=120)
    raw_away_team: str = Field(min_length=1, max_length=120)
