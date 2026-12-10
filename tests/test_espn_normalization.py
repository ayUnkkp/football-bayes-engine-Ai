import pytest

from app.data.normalization.fixtures import normalize_espn_event
from app.domain.enums import MatchStatus


def event(state="pre", completed=False, home_score="0", away_score="0"):
    return {
        "id": "espn-100",
        "date": "2026-12-12T15:00:00Z",
        "season": {"year": 2026},
        "competitions": [
            {
                "status": {"type": {"state": state, "completed": completed}},
                "competitors": [
                    {
                        "homeAway": "home",
                        "team": {"displayName": "Fulham"},
                        "score": home_score,
                    },
                    {
                        "homeAway": "away",
                        "team": {"displayName": "Brentford"},
                        "score": away_score,
                    },
                ],
            }
        ],
    }


def test_normalizes_scheduled_event_and_drops_placeholder_zero_scores():
    fixture = normalize_espn_event(
        event(), league_slug="eng.1", competition_name="Premier League"
    )

    assert fixture.provider_match_id == "espn-100"
    assert fixture.league_id == "eng.1"
    assert fixture.status == MatchStatus.SCHEDULED
    assert fixture.home_score is None
    assert fixture.away_score is None


def test_normalizes_finished_string_scores():
    fixture = normalize_espn_event(
        event("post", True, "2", "1"),
        league_slug="ger.1",
        competition_name="Bundesliga",
    )

    assert fixture.status == MatchStatus.FINISHED
    assert fixture.home_score == 2
    assert fixture.away_score == 1


def test_rejects_finished_event_without_final_scores():
    with pytest.raises(ValueError, match="both scores"):
        normalize_espn_event(
            event("post", True, None, None),
            league_slug="ger.1",
            competition_name="Bundesliga",
        )
