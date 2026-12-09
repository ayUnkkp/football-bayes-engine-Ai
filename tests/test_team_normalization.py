"""Tests for deterministic team-name normalization."""

import pytest

from app.data.normalization.teams import normalize_team_name


def test_normalizes_case_accents_and_punctuation() -> None:
    assert normalize_team_name("  Alavés  ") == "alaves"
    assert normalize_team_name("Paris-SG") == "paris sg"


def test_normalizes_repeated_whitespace() -> None:
    assert normalize_team_name("Bayern   Munich") == "bayern munich"


def test_rejects_empty_name() -> None:
    with pytest.raises(ValueError):
        normalize_team_name("   ")
