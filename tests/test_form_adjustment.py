import unittest

from form_adjustment import calculate_recent_form_lambdas


class RecentFormAdjustmentTests(unittest.TestCase):
    def test_missing_away_form_does_not_discard_home_form(self):
        result = calculate_recent_form_lambdas(
            1.50, 1.10,
            {"has_data": True, "avg_gf": 2.40, "avg_ga": 1.00,
             "recent_lines": ["a", "b", "c", "d", "e"]},
            {"has_data": False},
        )
        self.assertGreater(result["lambda_home"], 1.50)
        self.assertLess(result["lambda_away"], 1.10)  # Home defensive form still informs away lambda.
        self.assertEqual(result["away_matches_used"], 0)

    def test_no_recent_data_keeps_league_baseline(self):
        result = calculate_recent_form_lambdas(1.50, 1.10, {}, {}, False)
        self.assertAlmostEqual(result["lambda_home"], 1.50, places=6)
        self.assertAlmostEqual(result["lambda_away"], 1.10, places=6)

    def test_small_sample_is_shrunk_more_than_full_sample(self):
        one = calculate_recent_form_lambdas(
            1.50, 1.10,
            {"has_data": True, "avg_gf": 3.0, "avg_ga": 1.0,
             "recent_lines": ["a"]},
            {},
        )
        five = calculate_recent_form_lambdas(
            1.50, 1.10,
            {"has_data": True, "avg_gf": 3.0, "avg_ga": 1.0,
             "recent_lines": ["a", "b", "c", "d", "e"]},
            {},
        )
        self.assertGreater(five["lambda_home"], one["lambda_home"])
        self.assertEqual(one["home_matches_used"], 1)
        self.assertEqual(five["home_matches_used"], 5)

    def test_zero_opponent_strength_coverage_shrinks_recent_form(self):
        unverified = calculate_recent_form_lambdas(
            1.50, 1.10,
            {"has_data": True, "avg_gf": 3.0, "avg_ga": 1.0,
             "recent_lines": ["a", "b", "c", "d", "e"],
             "opponent_strength_coverage": 0},
            {},
        )
        legacy_full = calculate_recent_form_lambdas(
            1.50, 1.10,
            {"has_data": True, "avg_gf": 3.0, "avg_ga": 1.0,
             "recent_lines": ["a", "b", "c", "d", "e"]},
            {},
        )
        self.assertLess(unverified["home_form_reliability"], legacy_full["home_form_reliability"])
        self.assertLess(unverified["lambda_home"], legacy_full["lambda_home"])
        self.assertAlmostEqual(unverified["home_opponent_coverage_factor"], 0.5, places=6)

    def test_full_opponent_strength_coverage_preserves_form_weight(self):
        with_coverage = calculate_recent_form_lambdas(
            1.50, 1.10,
            {"has_data": True, "avg_gf": 3.0, "avg_ga": 1.0,
             "recent_lines": ["a", "b", "c", "d", "e"],
             "opponent_strength_coverage": 5},
            {},
        )
        without_field = calculate_recent_form_lambdas(
            1.50, 1.10,
            {"has_data": True, "avg_gf": 3.0, "avg_ga": 1.0,
             "recent_lines": ["a", "b", "c", "d", "e"]},
            {},
        )
        self.assertAlmostEqual(with_coverage["lambda_home"], without_field["lambda_home"], places=6)
        self.assertAlmostEqual(with_coverage["home_opponent_coverage_factor"], 1.0, places=6)

    def test_partial_opponent_coverage_scales_form_between_zero_and_full(self):
        partial = calculate_recent_form_lambdas(
            1.50, 1.10,
            {"has_data": True, "avg_gf": 3.0, "avg_ga": 1.0,
             "recent_lines": ["a", "b", "c", "d", "e"],
             "opponent_strength_coverage": 4},
            {},
        )
        no_coverage = calculate_recent_form_lambdas(
            1.50, 1.10,
            {"has_data": True, "avg_gf": 3.0, "avg_ga": 1.0,
             "recent_lines": ["a", "b", "c", "d", "e"],
             "opponent_strength_coverage": 0},
            {},
        )
        full = calculate_recent_form_lambdas(
            1.50, 1.10,
            {"has_data": True, "avg_gf": 3.0, "avg_ga": 1.0,
             "recent_lines": ["a", "b", "c", "d", "e"],
             "opponent_strength_coverage": 5},
            {},
        )
        self.assertLess(no_coverage["lambda_home"], partial["lambda_home"])
        self.assertLess(partial["lambda_home"], full["lambda_home"])

    def test_missing_values_are_neutral(self):
        result = calculate_recent_form_lambdas(
            1.50, 1.10,
            {"has_data": True, "avg_gf": None, "avg_ga": None,
             "recent_lines": ["a", "b"]},
            {},
        )
        self.assertAlmostEqual(result["lambda_home"], 1.50, places=6)
        self.assertAlmostEqual(result["lambda_away"], 1.10, places=6)

    def test_defensive_form_uses_opposite_venue_scoring_baseline(self):
        # Home team's conceded goals are benchmarked against away scoring;
        # away team's conceded goals are benchmarked against home scoring.
        result = calculate_recent_form_lambdas(
            1.50, 1.10,
            {"has_data": True, "avg_gf": 1.50, "avg_ga": 1.10,
             "recent_lines": ["a", "b", "c", "d", "e"]},
            {"has_data": True, "avg_gf": 1.10, "avg_ga": 1.50,
             "recent_lines": ["a", "b", "c", "d", "e"]},
        )
        self.assertAlmostEqual(result["home_defence_effective_factor"], 1.0, places=6)
        self.assertAlmostEqual(result["away_defence_effective_factor"], 1.0, places=6)
        self.assertAlmostEqual(result["lambda_home"], 1.50, places=6)
        self.assertAlmostEqual(result["lambda_away"], 1.10, places=6)


if __name__ == "__main__":
    unittest.main()
