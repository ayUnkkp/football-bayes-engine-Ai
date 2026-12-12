import unittest

from probability_backtest import PROBABILITY_MODEL_VERSION, evaluate_probability_archive


class ProbabilityBacktestTests(unittest.TestCase):
    def row(self, match_id, outcome="H", probs=(0.7, 0.2, 0.1), score=(2, 0)):
        return {
            "match_id": match_id,
            "feature_data": {
                "prematch_probability_model_version": PROBABILITY_MODEL_VERSION,
                "prematch_prob_home": probs[0],
                "prematch_prob_draw": probs[1],
                "prematch_prob_away": probs[2],
                "actual_outcome": outcome,
                "goals_h": score[0],
                "goals_a": score[1],
                "prematch_score_matrix": {"2-0": 0.2, "1-0": 0.15, "1-1": 0.1},
            },
        }

    def test_scores_saved_forecasts_and_exact_scorelines(self):
        rows = [self.row(str(i)) for i in range(10)]
        result = evaluate_probability_archive(rows)
        self.assertEqual(result["evaluated_matches"], 10)
        self.assertEqual(result["scoreline_samples"], 10)
        self.assertEqual(result["observed_frequencies"]["H"], 1.0)
        self.assertGreater(result["log_loss"], 0)

    def test_excludes_legacy_rows_without_matching_model_version(self):
        result = evaluate_probability_archive([{
            "feature_data": {"prematch_prob_home": 0.8, "goals_h": 1, "goals_a": 0}
        }])
        self.assertEqual(result["evaluated_matches"], 0)
        self.assertEqual(result["excluded_rows"]["wrong_model_version"], 1)

    def test_rejects_bad_probability_mass(self):
        row = self.row("bad")
        row["feature_data"]["prematch_prob_home"] = 0.9
        result = evaluate_probability_archive([row])
        self.assertEqual(result["evaluated_matches"], 0)
        self.assertEqual(result["excluded_rows"]["invalid_probabilities"], 1)


if __name__ == "__main__":
    unittest.main()
