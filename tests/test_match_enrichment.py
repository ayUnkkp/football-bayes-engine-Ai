from app.data.ingestion.enrichment import (
    extract_espn_match_data,
    find_espn_match,
    persist_espn_match_data,
    persist_supplemental_data,
)
from app.data.ingestion.fixtures import FixtureIngestionService

from test_fixture_ingestion import MemorySupabase, provider_fixture


def test_api_match_only_links_to_existing_espn_canonical_fixture():
    db = MemorySupabase()
    espn_record = provider_fixture()
    espn_record["fixture"]["id"] = 123
    FixtureIngestionService(db, provider_name="espn").ingest_records([espn_record])
    api_record = provider_fixture()
    api_record["fixture"]["id"] = 456
    from app.data.normalization.fixtures import normalize_api_football_fixture

    normalized = normalize_api_football_fixture(api_record)
    match_id = find_espn_match(db, normalized)
    assert match_id == db.tables["matches"][0]["match_id"]


def test_api_match_is_not_eligible_without_an_espn_fixture():
    db = MemorySupabase()
    from app.data.normalization.fixtures import normalize_api_football_fixture

    assert find_espn_match(db, normalize_api_football_fixture(provider_fixture())) is None


def test_enrichment_keeps_field_level_provenance_on_same_match():
    db = MemorySupabase()
    espn_record = provider_fixture()
    espn_record["fixture"]["id"] = 123
    FixtureIngestionService(db, provider_name="espn").ingest_records([espn_record])
    match_id = db.tables["matches"][0]["match_id"]
    saved = persist_supplemental_data(
        db,
        match_id=match_id,
        api_fixture_id="456",
        stats=[
            {"statistics": [{"type": "expected_goals", "value": "1.25"}]},
            {"statistics": [{"type": "expected_goals", "value": "0.80"}]},
        ],
        players=[{"team": {"name": "Bologna"}, "players": [{"player": {"id": 9, "name": "Player"}, "statistics": [{"games": {"rating": "7.2"}}]}]}],
        raw_home_team="Bologna",
        raw_away_team="Milan",
        raw_competition_name="Serie A",
    )
    enrichment = db.tables["dfis_match_enrichments"][0]
    assert saved is True
    assert enrichment["match_id"] == match_id
    assert enrichment["data"]["xg_home"] == 1.25
    assert enrichment["data"]["xg_away"] == 0.8
    assert enrichment["field_provenance"]["xg_home"]["provider"] == "api_football"
    assert db.tables["match_sources"][-1]["match_id"] == match_id


def test_espn_team_and_player_fields_are_kept_as_the_primary_data():
    db = MemorySupabase()
    summary = {
        "boxscore": {"teams": [
            {"homeAway": "home", "statistics": [
                {"name": "totalShots", "displayValue": "14"},
                {"name": "shotsOnTarget", "displayValue": "6"},
            ]},
            {"homeAway": "away", "statistics": [
                {"name": "effectiveTackles", "displayValue": "12"},
            ]},
        ]},
        "rosters": [{"homeAway": "home", "roster": [{
            "athlete": {"id": "10", "displayName": "Forward"},
            "stats": [{"name": "totalGoals", "value": 1}],
        }]}],
    }
    values = extract_espn_match_data(summary)
    assert values["team_statistics"]["home"]["totalShots"] == 14
    assert values["team_statistics"]["away"]["effectiveTackles"] == 12
    assert "player_ratings" not in values
    assert "xg_home" not in values
    stored = persist_espn_match_data(db, match_id="match-1", event_id="123", summary=summary)
    assert stored == values
    assert db.tables["dfis_match_enrichments"][0]["provider"] == "espn"


def test_api_football_only_persists_fields_marked_missing_from_espn():
    db = MemorySupabase()
    saved = persist_supplemental_data(
        db,
        match_id="match-1",
        api_fixture_id="456",
        stats=[
            {"team": {"name": "Bologna"}, "statistics": [{"type": "Expected Goals", "value": "1.25"}]},
            {"team": {"name": "Milan"}, "statistics": [{"type": "Expected Goals", "value": "0.80"}]},
        ],
        players=[{"team": {"name": "Bologna"}, "players": [{"player": {"id": 9, "name": "Player"}, "statistics": [{"games": {"rating": "7.2"}}]}]}],
        raw_home_team="Bologna",
        raw_away_team="Milan",
        raw_competition_name="Serie A",
        missing_fields={"player_ratings"},
    )
    assert saved is True
    data = db.tables["dfis_match_enrichments"][0]["data"]
    assert "player_ratings" in data
    assert "xg_home" not in data
    assert "xg_away" not in data
