import unittest

from player_performance import extract_player_match_performances, build_archived_player_profiles


class PlayerMatchPerformanceTests(unittest.TestCase):
    def setUp(self):
        self.payload = {
            "rosters": [
                {
                    "team": {"id": "100"},
                    "homeAway": "home",
                    "roster": [
                        {
                            "athlete": {"id": "11", "displayName": "A Striker", "jersey": "9"},
                            "position": {"abbreviation": "ST"},
                            "starter": True,
                        }
                    ],
                },
                {
                    "team": {"id": "200"},
                    "homeAway": "away",
                    "roster": [
                        {
                            "athlete": {"id": "22", "displayName": "B Midfielder"},
                            "position": {"abbreviation": "MF"},
                            "starter": False,
                        }
                    ],
                },
            ],
            "boxscore": {
                "players": [
                    {
                        "team": {"id": "100", "displayName": "Home FC"},
                        "statistics": [
                            {
                                "name": "general",
                                "keys": [
                                    "minutes", "goals", "assists", "totalShots",
                                    "shotsOnTarget", "keyPasses", "totalTackles",
                                    "interceptions",
                                ],
                                "athletes": [
                                    {
                                        "athlete": {"id": "11", "displayName": "A Striker"},
                                        "stats": ["90", "2", "0", "5", "3", "1", "0", "0"],
                                    }
                                ],
                            }
                        ],
                    },
                    {
                        "team": {"id": "200", "displayName": "Away FC"},
                        "statistics": [
                            {
                                "name": "general",
                                "keys": ["minutes", "goals", "assists", "totalShots", "shotsOnTarget"],
                                "athletes": [
                                    {
                                        "athlete": {"id": "22", "displayName": "B Midfielder"},
                                        "stats": ["90", "0", "1", "1", "0"],
                                    }
                                ],
                            }
                        ],
                    },
                ]
            },
        }

    def test_extracts_home_and_away_match_stats(self):
        result = extract_player_match_performances(self.payload, "100")
        self.assertEqual(set(result), {"11", "22"})
        home = result["11"]
        self.assertEqual(home["team_side"], "home")
        self.assertEqual(home["position"], "ST")
        self.assertTrue(home["starter"])
        self.assertEqual(home["metrics"]["goals"], 2.0)
        self.assertEqual(home["metrics"]["assists"], 0.0)
        self.assertEqual(home["metrics"]["shots"], 5.0)
        self.assertEqual(home["metrics"]["tackles"], 0.0)
        self.assertEqual(home["source"], "ESPN_summary_boxscore.players")

        away = result["22"]
        self.assertEqual(away["team_side"], "away")
        self.assertEqual(away["metrics"]["assists"], 1.0)

    def test_missing_fields_remain_none_not_zero(self):
        payload = {
            "boxscore": {
                "players": [
                    {
                        "team": {"id": "100"},
                        "statistics": [
                            {
                                "name": "general",
                                "keys": ["minutes"],
                                "athletes": [
                                    {
                                        "athlete": {"id": "11", "displayName": "A Striker"},
                                        "stats": ["90"],
                                    }
                                ],
                            }
                        ],
                    }
                ]
            }
        }
        result = extract_player_match_performances(payload, "100")
        self.assertEqual(result["11"]["metrics"]["minutes"], 90.0)
        self.assertIsNone(result["11"]["metrics"]["goals"])
        self.assertNotIn("goals", result["11"]["observed_fields"])

    def test_empty_summary_returns_empty_mapping(self):
        self.assertEqual(extract_player_match_performances({}, "100"), {})



    def test_archived_player_profiles_use_only_prior_matches_and_observed_metrics(self):
        from player_performance import build_archived_player_profiles

        archives = [
            {
                "match_date": "2026-12-01T18:00:00Z",
                "feature_data": {"player_performances": {"11": {
                    "name": "A Striker", "position": "ST",
                    "metrics": {
                        "minutes": 90, "goals": 1, "assists": 0, "shots": 4,
                        "shots_on_target": 2, "key_passes": 1,
                        "tackles": 0, "interceptions": 0, "clearances": 0,
                        "blocked_shots": 0, "progressive_passes": 3,
                        "progressive_carries": 1, "successful_dribbles": 1,
                        "passes_completed": 20, "saves": None,
                        "save_percentage": None, "clean_sheets": None,
                        "goals_against": None,
                    },
                }}},
            },
            {
                "match_date": "2026-12-20T18:00:00Z",
                "feature_data": {"player_performances": {"11": {
                    "name": "A Striker", "metrics": {"minutes": 90, "goals": 9},
                }}},
            },
        ]
        profiles = build_archived_player_profiles(archives, "2026-12-12T12:00:00Z")
        self.assertIn("astriker", profiles)
        self.assertEqual(profiles["astriker"]["matches"], 1)
        self.assertEqual(profiles["astriker"]["minutes"], 90)
        self.assertEqual(profiles["astriker"]["source"], "dfis_archived_match_performances")
        self.assertIsNone(profiles["astriker"]["goalkeeping"])

    def test_archived_profiles_fail_closed_without_target_date(self):
        from player_performance import build_archived_player_profiles
        self.assertEqual(build_archived_player_profiles([], None), {})


class ESPNPlayerRosterPerformanceTests(unittest.TestCase):
    def test_reads_espn_soccer_roster_stats_and_substitution_minutes(self):
        summary = {
            "boxscore": {"form": [
                {"team": {"id": "10", "displayName": "Home FC"}},
                {"team": {"id": "20", "displayName": "Away FC"}},
            ]},
            "rosters": [
                {
                    "homeAway": "home",
                    "team": {"id": "10", "displayName": "Home FC"},
                    "roster": [
                        {
                            "athlete": {"id": "101", "displayName": "Starter One", "jersey": "9"},
                            "starter": True,
                            "position": {"abbreviation": "F"},
                            "subbedIn": False,
                            "subbedOut": {"didSub": True, "clock": {"displayValue": "75'"}},
                            "stats": [
                                {"name": "Goals", "value": "1"},
                                {"name": "Total Shots", "value": "3"},
                                {"name": "Shots On Target", "value": "2"},
                                {"name": "Assists", "value": "0"},
                            ],
                        },
                        {
                            "athlete": {"id": "102", "displayName": "Substitute Two"},
                            "starter": False,
                            "position": {"abbreviation": "M"},
                            "subbedIn": {"didSub": True, "clock": {"displayValue": "60'"}},
                            "subbedOut": False,
                            "stats": [
                                {"name": "Assists", "value": "1"},
                                {"name": "Total Shots", "value": "1"},
                                {"name": "Shots On Target", "value": "1"},
                            ],
                        },
                        {
                            "athlete": {"id": "103", "displayName": "Unused Sub"},
                            "starter": False,
                            "subbedIn": False,
                            "subbedOut": False,
                        },
                    ],
                },
                {
                    "homeAway": "away",
                    "team": {"id": "20", "displayName": "Away FC"},
                    "roster": [{
                        "athlete": {"id": "201", "displayName": "Away Defender"},
                        "starter": True,
                        "position": {"abbreviation": "D"},
                        "subbedIn": False,
                        "subbedOut": False,
                        "stats": [
                            {"name": "Tackles", "value": "4"},
                            {"name": "Interceptions", "value": "2"},
                            {"name": "Clearances", "value": "5"},
                        ],
                    }],
                },
            ],
        }
        rows = extract_player_match_performances(summary, "10")
        self.assertEqual(set(rows), {"101", "102", "201"})
        self.assertEqual(rows["101"]["team_side"], "home")
        self.assertTrue(rows["101"]["starter"])
        self.assertEqual(rows["101"]["metrics"]["minutes"], 75.0)
        self.assertEqual(rows["101"]["metrics"]["goals"], 1.0)
        self.assertEqual(rows["101"]["metrics"]["shots"], 3.0)
        self.assertFalse(rows["102"]["starter"])
        self.assertEqual(rows["102"]["metrics"]["minutes"], 30.0)
        self.assertEqual(rows["102"]["metrics"]["assists"], 1.0)
        self.assertEqual(rows["201"]["team_side"], "away")
        self.assertEqual(rows["201"]["metrics"]["minutes"], 90.0)
        self.assertIsNone(rows["201"]["metrics"]["goals"])

    def test_reads_nested_stat_categories_and_common_defensive_aliases(self):
        summary = {
            "rosters": [{
                "homeAway": "home",
                "team": {"id": "10", "displayName": "Home FC"},
                "roster": [{
                    "athlete": {"id": "401", "displayName": "Nested Defender"},
                    "starter": True,
                    "stats": [{
                        "name": "Defensive",
                        "statistics": [
                            {"displayName": "Tackles Won", "displayValue": "4"},
                            {"name": "Total Interceptions", "value": 3},
                            {"abbreviation": "clearances", "value": 7},
                            {"name": "Shots Blocked", "value": 2},
                        ],
                    }],
                }],
            }],
        }
        row = extract_player_match_performances(summary, "10")["401"]
        self.assertEqual(row["metrics"]["tackles"], 4.0)
        self.assertEqual(row["metrics"]["interceptions"], 3.0)
        self.assertEqual(row["metrics"]["clearances"], 7.0)
        self.assertEqual(row["metrics"]["blocked_shots"], 2.0)

    def test_missing_roster_stats_are_not_fabricated_as_zero(self):
        summary = {
            "rosters": [{
                "homeAway": "home",
                "team": {"id": "10", "displayName": "Home FC"},
                "roster": [{
                    "athlete": {"id": "101", "displayName": "Starter One"},
                    "starter": True,
                    "subbedIn": False,
                    "subbedOut": False,
                }],
            }]
        }
        rows = extract_player_match_performances(summary, "10")
        self.assertEqual(rows["101"]["metrics"]["minutes"], 90.0)
        self.assertIsNone(rows["101"]["metrics"]["goals"])
        self.assertIsNone(rows["101"]["metrics"]["shots"])
        self.assertEqual(rows["101"]["stat_field_count"], 1)

    def test_roster_match_rows_can_build_future_player_profiles(self):
        rows = extract_player_match_performances({
            "rosters": [{
                "homeAway": "home",
                "team": {"id": "10", "displayName": "Home FC"},
                "roster": [{
                    "athlete": {"id": "101", "displayName": "Starter One"},
                    "starter": True,
                    "subbedIn": False,
                    "subbedOut": False,
                    "stats": [
                        {"name": "Goals", "value": "1"},
                        {"name": "Total Shots", "value": "3"},
                        {"name": "Shots On Target", "value": "2"},
                    ],
                }],
            }]
        }, "10")
        profiles = build_archived_player_profiles([{
            "match_date": "2026-12-11T12:00:00+00:00",
            "feature_data": {"player_performances": rows},
        }], "2026-12-12T12:00:00+00:00")
        self.assertIn("starterone", profiles)
        self.assertGreater(profiles["starterone"]["minutes"], 0)
        self.assertEqual(profiles["starterone"]["source"], "dfis_archived_match_performances")


    def test_derives_substitution_minutes_from_plays_and_skips_unused_bench(self):
        summary = {
            "rosters": [{
                "homeAway": "home",
                "team": {"id": "10", "displayName": "Home FC"},
                "roster": [
                    {
                        "athlete": {"id": "301", "displayName": "Injured Starter"},
                        "starter": True,
                        "subbedIn": False,
                        "subbedOut": True,
                        "plays": [{"substitution": True, "clock": {"displayValue": "26'"}}],
                        "stats": [{"name": "Total Shots", "value": "1"}],
                    },
                    {
                        "athlete": {"id": "302", "displayName": "Late Substitute"},
                        "starter": False,
                        "subbedIn": True,
                        "subbedOut": False,
                        "plays": [{"substitution": True, "clock": {"displayValue": "70'"}}],
                        "stats": [{"name": "Total Shots", "value": "1"}],
                    },
                    {
                        "athlete": {"id": "303", "displayName": "Unused Bench"},
                        "starter": False,
                        "subbedIn": False,
                        "subbedOut": False,
                        "stats": [
                            {"name": "Total Shots", "value": "0"},
                            {"name": "Goals", "value": "0"},
                        ],
                    },
                ],
            }]
        }
        rows = extract_player_match_performances(summary, "10")
        self.assertEqual(set(rows), {"301", "302"})
        self.assertEqual(rows["301"]["metrics"]["minutes"], 26.0)
        self.assertEqual(rows["302"]["metrics"]["minutes"], 20.0)
        self.assertNotIn("303", rows)


    def test_player_profiles_separate_long_term_ability_from_recent_form(self):
        def row(name, goals, shots, match_date):
            return {
                "match_date": match_date,
                "feature_data": {"player_performances": {"p1": {
                    "name": name, "athlete_id": "p1", "position": "ST", "starter": True,
                    "metrics": {"minutes": 90, "goals": goals, "shots": shots,
                                "shots_on_target": max(0, goals), "assists": 0},
                }}},
            }

        profiles = build_archived_player_profiles([
            row("Form Striker", 0, 1, "2026-06-01T12:00:00Z"),
            row("Form Striker", 2, 5, "2026-12-11T12:00:00Z"),
        ], "2026-12-12T12:00:00Z")
        profile = profiles["formstriker"]
        self.assertGreater(profile["recent_form"]["attack"], profile["long_term"]["attack"])
        self.assertGreater(profile["recent_reliability"], 0)
        self.assertEqual(profile["profile_version"], "v3_role_time_decay_sparse_safe")
        self.assertEqual(profile["starts"], 2)
        self.assertIsNone(profile["creation"])
        self.assertIsNone(profile["defense"])
        self.assertIsNone(profile["progression"])

    def test_role_specific_reference_rates_are_not_identical(self):
        common = {"minutes": 90, "goals": 0, "shots": 2, "shots_on_target": 1, "assists": 0}
        archives = [{
            "match_date": "2026-12-11T12:00:00Z",
            "feature_data": {"player_performances": {
                "st": {"name": "Role Striker", "position": "ST", "metrics": common},
                "cb": {"name": "Role Defender", "position": "CB", "metrics": common},
            }},
        }]
        profiles = build_archived_player_profiles(archives, "2026-12-12T12:00:00Z")
        self.assertNotEqual(profiles["rolestriker"]["attack"], profiles["roledefender"]["attack"])


    def test_compound_espn_position_codes_map_to_correct_role_family(self):
        metrics = {"minutes": 90, "goals": 0, "shots": 2, "shots_on_target": 1, "assists": 0}
        archives = [{
            "match_date": "2026-12-11T12:00:00Z",
            "feature_data": {"player_performances": {
                "cf": {"name": "Wide Forward", "position": "CF-R", "metrics": metrics},
                "cd": {"name": "Centre Defender", "position": "CD-L", "metrics": metrics},
                "cm": {"name": "Central Midfielder", "position": "CM-L", "metrics": metrics},
                "am": {"name": "Attacking Midfielder", "position": "AM-R", "metrics": metrics},
                "dm": {"name": "Defensive Midfielder", "position": "DM-L", "metrics": metrics},
                "rf": {"name": "Right Forward", "position": "RF", "metrics": metrics},
            }},
        }]
        profiles = build_archived_player_profiles(archives, "2026-12-12T12:00:00Z")
        self.assertNotEqual(profiles["wideforward"]["attack"], profiles["centredefender"]["attack"])
        self.assertNotEqual(profiles["centredefender"]["attack"], profiles["centralmidfielder"]["attack"])
        self.assertNotEqual(profiles["attackingmidfielder"]["attack"], profiles["defensivemidfielder"]["attack"])
        self.assertNotEqual(profiles["rightforward"]["attack"], profiles["centralmidfielder"]["attack"])


if __name__ == "__main__":
    unittest.main()
