"""Tests for provider competition coverage normalization."""

import pytest

from app.data.normalization.competitions import normalize_api_football_competition


def provider_competition():
    return {
        "league": {"id": 39, "name": "Premier League", "type": "League"},
        "country": {"name": "England"},
        "seasons": [
            {
                "year": 2025,
                "coverage": {
                    "fixtures": {
                        "events": False,
                        "lineups": False,
                        "statistics_fixtures": False,
                        "statistics_players": False,
                    },
                    "standings": True,
                    "players": True,
                    "injuries": False,
                    "odds": False,
                },
            },
            {
                "year": 2026,
                "coverage": {
                    "fixtures": {
                        "events": True,
                        "lineups": True,
                        "statistics_fixtures": True,
                        "statistics_players": False,
                    },
                    "standings": True,
                    "players": True,
                    "injuries": True,
                    "odds": False,
                },
            },
        ],
    }


def test_normalizes_one_entry_per_season_and_keeps_coverage_separate():
    entries = normalize_api_football_competition(provider_competition())

    assert len(entries) == 2
    assert entries[0].season == "2025"
    assert entries[0].data_tier == "results_only"
    assert entries[1].season == "2026"
    assert entries[1].data_tier == "rich_match_data"
    assert entries[1].coverage["statistics_players"] is False
    assert entries[1].coverage["injuries"] is True


def test_partial_match_coverage_is_classified_as_standard():
    payload = provider_competition()
    payload["seasons"] = [
        {
            "year": 2026,
            "coverage": {
                "fixtures": {"events": True, "lineups": False},
                "standings": True,
            },
        }
    ]

    entries = normalize_api_football_competition(payload)

    assert entries[0].data_tier == "standard_match_data"
    assert entries[0].coverage["lineups"] is False
    assert entries[0].coverage["statistics_fixtures"] is False


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"league": {}, "country": {}, "seasons": []}, "league.id"),
        (
            {"league": {"id": 39, "name": "Premier League"}, "country": {}, "seasons": {}},
            "seasons must be a list",
        ),
    ],
)
def test_invalid_competition_catalog_payload_is_rejected(payload, message):
    with pytest.raises(ValueError, match=message):
        normalize_api_football_competition(payload)
