import unittest
from match_context import apply_pre_match_context, team_schedule_context

class MatchContextTests(unittest.TestCase):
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
