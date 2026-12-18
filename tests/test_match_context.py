import unittest
from match_context import (
    apply_pre_match_context,
    calculate_pre_match_injury_adjustment,
    team_schedule_context,
    neutral_site_goal_baselines,
    resolve_venue_advantage_side,
)

class MatchContextTests(unittest.TestCase):
    def test_neutral_site_equalizes_home_and_away_goal_baselines(self):
        self.assertEqual(
            neutral_site_goal_baselines(1.52, 1.18, neutral_site=True),
            (1.35, 1.35),
        )

    def test_non_neutral_goal_baselines_are_unchanged(self):
        self.assertEqual(
            neutral_site_goal_baselines(1.52, 1.18, neutral_site=False),
            (1.52, 1.18),
        )

    def test_inverted_cup_tie_assigns_venue_advantage_to_actual_host(self):
        side = resolve_venue_advantage_side(
            "Stade de la Meinau", "Oberlauterbach", "Strasbourg",
        )
        self.assertEqual(side, "away")

    def test_known_stadium_keeps_home_advantage_when_owner_is_listed_home(self):
        side = resolve_venue_advantage_side(
            "Stade de la Meinau", "Strasbourg", "Oberlauterbach",
        )
        self.assertEqual(side, "home")

    def test_confirmed_neutral_site_overrides_known_stadium_owner(self):
        side = resolve_venue_advantage_side(
            "Stade de la Meinau", "Oberlauterbach", "Strasbourg",
            neutral_site=True,
        )
        self.assertEqual(side, "neutral")

    def test_away_host_receives_reversed_goal_baseline(self):
        self.assertEqual(
            neutral_site_goal_baselines(
                1.52, 1.18, neutral_site=False, venue_advantage_side="away",
            ),
            (1.18, 1.52),
        )

    def test_missing_context_is_neutral(self):
        out = apply_pre_match_context(1.6, 1.1)
        self.assertAlmostEqual(out["lambda_home"], 1.6)
        self.assertAlmostEqual(out["lambda_away"], 1.1)
        self.assertFalse(out["match_importance"]["available"])

    def test_fatigue_only_reduces_affected_side(self):
        out = apply_pre_match_context(1.6, 1.1,
            home_schedule={"available": True, "rest_days": 2, "matches_last_7d": 3},
            away_schedule={"available": True, "rest_days": 6, "matches_last_7d": 1})
        self.assertLess(out["lambda_home"], 1.6)
        self.assertAlmostEqual(out["lambda_away"], 1.1)
        self.assertGreaterEqual(out["home_fatigue_factor"], 0.94)

    def test_attack_profile_is_bounded_and_sample_shrunk(self):
        peers = {f"t{i}": {"matches": 20, "accuracy_n": 20, "avg_shots": 10,
                           "avg_sot": 4, "avg_possession": 50} for i in range(5)}
        strong = {"matches": 30, "accuracy_n": 30, "avg_shots": 16,
                  "avg_sot": 7, "avg_possession": 60}
        out = apply_pre_match_context(1.5, 1.0, strong, None, peers)
        self.assertGreater(out["lambda_home"], 1.5)
        self.assertLessEqual(out["home_context_factor"], 1.035)
        self.assertAlmostEqual(out["lambda_away"], 1.0)

    def test_confirmed_lineup_changes_lambda_and_preserves_lineup_context(self):
        strong = {"starter_count": 11, "bench_count": 8, "confidence": "estimated",
                  "attack_index": 1.10, "creation_index": 1.08, "finishing_index": 1.06,
                  "progression_index": 1.04, "defense_index": 1.05,
                  "bench_attack_index": 1.04, "bench_defense_index": 1.03, "rotation_count": 1}
        weak = {"starter_count": 11, "bench_count": 8, "confidence": "estimated",
                "attack_index": 0.90, "creation_index": 0.92, "finishing_index": 0.94,
                "progression_index": 0.96, "defense_index": 0.90,
                "bench_attack_index": 0.95, "bench_defense_index": 0.94, "rotation_count": 6}
        out = apply_pre_match_context(1.5, 1.2, home_lineup=strong, away_lineup=weak)
        self.assertGreater(out["lambda_home"], 1.5)
        self.assertGreater(out["home_lineup_factor"], 1.0)
        self.assertEqual(out["home_lineup_context"]["own_lineup"]["rotation_count"], 1)

    def test_unconfirmed_lineup_is_neutral(self):
        partial = {"starter_count": 7, "confidence": "low_confidence", "attack_index": 1.15}
        out = apply_pre_match_context(1.5, 1.2, home_lineup=partial, away_lineup=None)
        self.assertAlmostEqual(out["lambda_home"], 1.5)
        self.assertAlmostEqual(out["lambda_away"], 1.2)

    def test_verified_out_forward_reduces_own_attack_lambda(self):
        profiles = {
            "star striker": {
                "athlete_id": "p100", "minutes": 2700, "appearances": 30,
                "reliability": 0.80, "position": "ST",
                "attack": 1.10, "creation": 1.10,
                "finishing": 1.10, "progression": 1.10,
            }
        }
        injury = {
            "available": True, "source": "espn_match_summary",
            "home": {"players": [{
                "athlete_id": "p100", "athlete_name": "Star Striker",
                "position": "ST", "status": "Out",
            }]},
            "away": {"players": []},
        }
        out = apply_pre_match_context(
            1.50, 1.10, injury_context=injury, player_profiles=profiles,
        )
        self.assertLess(out["lambda_home"], 1.50)
        self.assertAlmostEqual(out["lambda_away"], 1.10)
        self.assertTrue(out["injury_context"]["applied"])
        self.assertEqual(out["injury_context"]["home"]["applied"], 1)

    def test_absent_goalkeeper_increases_opponent_lambda(self):
        profiles = {
            "keeper one": {
                "athlete_id": "gk1", "minutes": 2700, "appearances": 30,
                "reliability": 0.80, "position": "GK",
                "goalkeeping": 1.10,
            }
        }
        injury = {
            "available": True,
            "home": {"players": [{
                "athlete_id": "gk1", "athlete_name": "Keeper One",
                "position": "GK", "status": "Out",
            }]},
            "away": {"players": []},
        }
        out = apply_pre_match_context(
            1.50, 1.10, injury_context=injury, player_profiles=profiles,
        )
        self.assertAlmostEqual(out["lambda_home"], 1.50)
        self.assertGreater(out["lambda_away"], 1.10)
        self.assertGreater(out["injury_context"]["home_defence_factor"], 1.0)

    def test_doubtful_absence_has_smaller_effect_than_confirmed_out(self):
        profiles = {
            "key midfielder": {
                "athlete_id": "m1", "minutes": 2400, "appearances": 30,
                "reliability": 0.75, "position": "AM",
                "attack": 1.08, "creation": 1.15,
                "finishing": 1.05, "progression": 1.12,
            }
        }
        def factor(status):
            return calculate_pre_match_injury_adjustment({
                "available": True,
                "home": {"players": [{
                    "athlete_id": "m1", "athlete_name": "Key Midfielder",
                    "position": "AM", "status": status,
                }]},
                "away": {"players": []},
            }, profiles)["home_lambda_factor"]
        self.assertLess(factor("Out"), factor("Doubtful"))
        self.assertLess(factor("Doubtful"), 1.0)

    def test_unmatched_or_unconfirmed_news_does_not_change_lambda(self):
        profiles = {}
        injury = {
            "available": True,
            "home": {"players": [
                {"athlete_name": "Unknown Player", "status": "Out"},
                {"athlete_name": "Another Player", "status": "Questionable"},
            ]},
            "away": {"players": []},
        }
        out = apply_pre_match_context(
            1.50, 1.10, injury_context=injury, player_profiles=profiles,
        )
        self.assertAlmostEqual(out["lambda_home"], 1.50)
        self.assertAlmostEqual(out["lambda_away"], 1.10)
        self.assertFalse(out["injury_context"]["applied"])
        self.assertEqual(len(out["injury_context"]["unmatched_players"]), 2)

    def test_confirmed_lineups_do_not_double_count_injuries(self):
        profiles = {
            "star striker": {
                "athlete_id": "p100", "minutes": 2700, "appearances": 30,
                "reliability": 0.80, "position": "ST",
                "attack": 1.10, "creation": 1.10,
                "finishing": 1.10, "progression": 1.10,
            }
        }
        injury = {
            "available": True,
            "home": {"players": [{
                "athlete_id": "p100", "athlete_name": "Star Striker",
                "position": "ST", "status": "Out",
            }]},
            "away": {"players": []},
        }
        out = apply_pre_match_context(
            1.50, 1.10, injury_context=injury,
            player_profiles=profiles, lineup_confirmed=True,
        )
        self.assertAlmostEqual(out["lambda_home"], 1.50)
        self.assertAlmostEqual(out["lambda_away"], 1.10)
        self.assertEqual(
            out["injury_context"]["reason"],
            "confirmed_lineup_already_reflects_availability",
        )

    def test_missing_injury_feed_is_neutral(self):
        out = apply_pre_match_context(
            1.50, 1.10,
            injury_context={"available": False, "home": {}, "away": {}},
        )
        self.assertAlmostEqual(out["lambda_home"], 1.50)
        self.assertAlmostEqual(out["lambda_away"], 1.10)
        self.assertEqual(out["injury_context"]["reason"], "injury_feed_unavailable")

    def test_rest_days_from_finished_matches(self):
        matches = {"old": {"status": "FINISHED", "home_team": "A", "away_team": "B",
                    "home_score": 1, "away_score": 0, "match_date": "2026-12-09T15:00:00Z"},
                   "future": {"status": "SCHEDULED", "home_team": "A", "away_team": "C",
                    "match_date": "2026-12-13T15:00:00Z"}}
        ctx = team_schedule_context("A", "future", "2026-12-12T15:00:00Z", matches)
        self.assertTrue(ctx["available"])
        self.assertAlmostEqual(ctx["rest_days"], 3.0)
        self.assertEqual(ctx["matches_last_7d"], 1)

if __name__ == "__main__":
    unittest.main()
