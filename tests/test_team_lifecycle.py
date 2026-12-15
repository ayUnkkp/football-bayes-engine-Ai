import unittest
from datetime import date

from team_lifecycle import (
    football_season_window,
    is_domestic_tier_slug,
    observed_name_matches_identity,
    provider_identity_cache_key,
)


class TeamLifecycleTests(unittest.TestCase):
    def test_provider_ids_are_scoped_by_competition_namespace(self):
        self.assertNotEqual(
            provider_identity_cache_key("espn", "eng.1", "123"),
            provider_identity_cache_key("espn", "uefa.champions", "123"),
        )
        self.assertEqual(
            provider_identity_cache_key(" ESPN ", "ENG.1", "123"),
            provider_identity_cache_key("espn", "eng.1", "123"),
        )

    def test_european_season_rollover_is_kickoff_date_based(self):
        self.assertEqual(
            football_season_window("2026-12-15T20:00:00Z"),
            ("2026/27", date(2026, 7, 1), date(2027, 6, 30)),
        )
        self.assertEqual(
            football_season_window("2027-07-01"),
            ("2027/28", date(2027, 7, 1), date(2028, 6, 30)),
        )
        self.assertEqual(football_season_window("2027-06-30")[0], "2026/27")

    def test_only_domestic_leagues_are_tier_evidence(self):
        self.assertTrue(is_domestic_tier_slug("eng.1"))
        self.assertTrue(is_domestic_tier_slug("esp.4"))
        self.assertTrue(is_domestic_tier_slug("ita.3"))
        self.assertFalse(is_domestic_tier_slug("eng.fa"))
        self.assertFalse(is_domestic_tier_slug("uefa.champions"))
        self.assertFalse(is_domestic_tier_slug("esp.copa_del_rey"))

    def test_identity_validation_never_uses_fuzzy_matching(self):
        aliases = {"milan": "AC Milan", "man utd": "Manchester United"}
        self.assertTrue(observed_name_matches_identity("Milan", "AC Milan", aliases))
        self.assertTrue(observed_name_matches_identity("Manchester United", "Man Utd", aliases))
        self.assertFalse(observed_name_matches_identity("Manchester City", "Manchester United", aliases))
        self.assertFalse(observed_name_matches_identity("Paris FC", "Paris Saint-Germain", aliases))
        self.assertFalse(observed_name_matches_identity("Unknown FC", "Known FC", aliases))


    def test_schedule_discovery_extracts_namespaced_fixture_teams(self):
        from team_lifecycle import scheduled_fixture_team_payloads

        fixtures = scheduled_fixture_team_payloads([
            {
                "league_slug": "uefa.champions",
                "event": {
                    "date": "2026-12-15T20:00:00Z",
                    "competitions": [{
                        "competitors": [
                            {"homeAway": "away", "team": {"id": "9002", "displayName": "New Club B"}},
                            {"homeAway": "home", "team": {"id": "9001", "displayName": "New Club A"}},
                        ]
                    }],
                },
            },
            {
                "league_slug": "ita.1",
                "event": {
                    "date": "2026-12-16T19:45:00Z",
                    "competitions": [{
                        "competitors": [
                            {"homeAway": "home", "team": {"id": "1001", "displayName": "Club C"}},
                            {"homeAway": "away", "team": {"id": "1002", "displayName": "Club D"}},
                        ]
                    }],
                },
            },
        ])
        self.assertEqual(len(fixtures), 2)
        self.assertEqual(fixtures[0]["namespace"], "uefa.champions")
        self.assertEqual(fixtures[0]["home_team_payload"]["id"], "9001")
        self.assertEqual(fixtures[0]["away_team_payload"]["id"], "9002")
        self.assertEqual(fixtures[0]["kickoff_at"], "2026-12-15T20:00:00Z")
        self.assertEqual(fixtures[1]["namespace"], "ita.1")

    def test_schedule_discovery_skips_incomplete_or_same_team_fixtures(self):
        from team_lifecycle import scheduled_fixture_team_payloads

        fixtures = scheduled_fixture_team_payloads([
            {
                "league_slug": "ita.1",
                "event": {
                    "date": "2026-12-15T20:00:00Z",
                    "competitions": [{
                        "competitors": [
                            {"homeAway": "home", "team": {"id": "1", "displayName": "Only One"}},
                        ]
                    }],
                },
            },
            {
                "league_slug": "ita.1",
                "event": {
                    "date": "2026-12-15T20:00:00Z",
                    "competitions": [{
                        "competitors": [
                            {"homeAway": "home", "team": {"id": "1", "displayName": "Same Club"}},
                            {"homeAway": "away", "team": {"id": "1", "displayName": "Same Club"}},
                        ]
                    }],
                },
            },
            {"league_slug": "ita.1", "event": {"date": "2026-12-15T20:00:00Z"}},
        ])
        self.assertEqual(fixtures, [])


if __name__ == "__main__":
    unittest.main()
