import unittest

from matchup_backtest import evaluate_opponent_matchup_rows


class OpponentMatchupBacktestTests(unittest.TestCase):
    def row(self, match_id, base_h, base_a, adj_h, adj_a, goals_h, goals_a,
            version="DFIS-feature-archive-v3-conservative-matchup"):
        return {
            "match_id": match_id,
            "match_date": "2026-12-12T12:00:00Z",
            "league": "Test League",
            "feature_data": {
                "model_version": version,
                "goals_h": goals_h,
                "goals_a": goals_a,
                "opponent_matchup": {
                    "baseline_lambda_home": base_h,
                    "baseline_lambda_away": base_a,
                    "matchup_lambda_home_before_ml": adj_h,
                    "matchup_lambda_away_before_ml": adj_a,
                },
            },
        }

    def test_detects_improved_overlay_on_synthetic_data(self):
        rows = [
            self.row(str(i), 2.0, 1.0, 1.5, 1.0, 1, 1)
            for i in range(30)
        ]
        result = evaluate_opponent_matchup_rows(rows)
        self.assertEqual(result["evaluated_matches"], 30)
        self.assertEqual(result["verdict"], "promising_not_yet_proven")
        self.assertGreater(result["mae_improvement_pct"], 0)

    def test_excludes_old_archive_versions(self):
        rows = [
            self.row("old", 2.0, 1.0, 1.5, 1.0, 1, 1,
                     version="DFIS-feature-archive-v2-opponent-matchup")
        ]
        result = evaluate_opponent_matchup_rows(rows)
        self.assertEqual(result["evaluated_matches"], 0)
        self.assertEqual(result["excluded_rows"]["wrong_archive_version"], 1)

    def test_rejects_missing_or_invalid_lambdas(self):
        rows = [self.row("bad", 0.0, 1.0, 1.5, 1.0, 1, 1)]
        result = evaluate_opponent_matchup_rows(rows)
        self.assertEqual(result["evaluated_matches"], 0)
        self.assertEqual(result["excluded_rows"]["invalid_values"], 1)


if __name__ == "__main__":
    unittest.main()
