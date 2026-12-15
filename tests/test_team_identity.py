from team_identity import (
    build_team_alias_map,
    canonical_team_key,
    canonical_team_name,
    merge_team_rating_rows,
)


def test_verified_cross_competition_aliases_share_one_identity():
    assert canonical_team_key("AC Milan") == canonical_team_key("Milan")
    assert canonical_team_key("Inter") == canonical_team_key("Internazionale")
    assert canonical_team_key("Atl. Madrid") == canonical_team_key("Atlético Madrid")
    assert canonical_team_key("Ath Bilbao") == canonical_team_key("Athletic Club")
    assert canonical_team_key("Ath Madrid") == canonical_team_key("Atlético Madrid")
    assert canonical_team_key("Barça") == canonical_team_key("Barcelona")
    assert canonical_team_key("Bayern") == canonical_team_key("Bayern Munich")
    assert canonical_team_key("Feyenoord") == canonical_team_key("Feyenoord Rotterdam")
    assert canonical_team_key("Viking") == canonical_team_key("Viking FK")
    assert canonical_team_key("Slavia Praha") == canonical_team_key("Slavia Prague")
    assert canonical_team_key("PAE AEK") == canonical_team_key("AEK Athens")


def test_common_provider_spellings_resolve_without_fuzzy_matching():
    assert canonical_team_name("Man Utd") == "Manchester United"
    assert canonical_team_name("Brighton") == "Brighton & Hove Albion"
    assert canonical_team_name("FC Koln") == "FC Cologne"
    assert canonical_team_name("Nott'm Forest") == "Nottingham Forest"
    assert canonical_team_name("unknown united") == "unknown united"


def test_similar_but_distinct_clubs_are_never_merged():
    assert canonical_team_key("Manchester City") != canonical_team_key("Manchester United")
    assert canonical_team_key("Paris FC") != canonical_team_key("Paris Saint-Germain")
    assert canonical_team_key("Real Madrid") != canonical_team_key("Atlético Madrid")


def test_database_aliases_are_used_only_when_unambiguous():
    teams = [
        {"team_id": "1", "canonical_name": "Example FC"},
        {"team_id": "2", "canonical_name": "Other FC"},
    ]
    aliases = [
        {"team_id": "1", "alias": "Example Football Club"},
        {"team_id": "2", "alias": "Shared Name"},
        {"team_id": "1", "alias": "Shared Name"},
    ]
    mapping = build_team_alias_map(teams, aliases)
    assert canonical_team_name("Example Football Club", mapping) == "Example FC"
    assert canonical_team_name("Shared Name", mapping) == "Shared Name"


def test_split_rating_rows_are_sample_weighted_not_overwritten():
    rows = [
        {"team_name": "AC Milan", "attack_strength": 1.2, "defense_weakness": 0.9, "matches_learned": 3},
        {"team_name": "Milan", "attack_strength": 0.9, "defense_weakness": 1.1, "matches_learned": 1},
    ]
    merged = merge_team_rating_rows(rows)
    assert list(merged) == ["AC Milan"]
    assert merged["AC Milan"]["matches_learned"] == 4
    assert round(merged["AC Milan"]["attack_strength"], 4) == 1.125
    assert round(merged["AC Milan"]["defense_weakness"], 4) == 0.95
