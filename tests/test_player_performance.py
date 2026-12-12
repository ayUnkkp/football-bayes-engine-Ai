import unittest

from player_performance import extract_player_match_performances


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


if __name__ == "__main__":
    unittest.main()
