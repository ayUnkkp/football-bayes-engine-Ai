import unittest

from opponent_learning import (
    build_opponent_strength_context,
    condition_process_evidence,
)


class OpponentStrengthContextTests(unittest.TestCase):
    def test_attack_and_defence_use_different_opponent_dimensions(self):
        context = build_opponent_strength_context({
            "home_attack_effective": 1.20,
            "home_defense_weakness_effective": 0.80,
            "away_attack_effective": 0.90,
            "away_defense_weakness_effective": 1.25,
        })
        self.assertAlmostEqual(context["home_attack_challenge"], 0.80)
        self.assertAlmostEqual(context["away_attack_challenge"], 1.25)
        self.assertAlmostEqual(context["home_defence_challenge"], 0.90)
        self.assertAlmostEqual(context["away_defence_challenge"], 1.20)
        self.assertEqual(context["source"], "prematch_opponent_matchup")

    def test_raw_strength_is_shrunk_by_pre_match_reliability(self):
        context = build_opponent_strength_context({
            "home_attack_strength_raw": 1.40,
            "home_attack_reliability": 0.50,
        })
        self.assertAlmostEqual(context["away_defence_challenge"], 1.20)
        self.assertEqual(context["source"], "prematch_opponent_matchup")

    def test_missing_context_is_neutral(self):
        context = build_opponent_strength_context({})
        self.assertEqual(context["source"], "neutral_missing_context")
        for key in (
            "home_attack_challenge", "away_attack_challenge",
            "home_defence_challenge", "away_defence_challenge",
        ):
            self.assertEqual(context[key], 1.0)

    def test_positive_evidence_is_dampened_against_weak_opposition(self):
        adjusted, factor = condition_process_evidence(1.0, 0.70)
        self.assertLess(adjusted, 1.0)
        self.assertLess(factor, 1.0)

    def test_positive_evidence_is_boosted_against_strong_opposition(self):
        adjusted, factor = condition_process_evidence(1.0, 1.40)
        self.assertGreater(adjusted, 1.0)
        self.assertGreater(factor, 1.0)

    def test_underperformance_against_weak_opposition_is_more_concerning(self):
        adjusted, factor = condition_process_evidence(-1.0, 0.70)
        self.assertLess(adjusted, -1.0)
        self.assertGreater(factor, 1.0)

    def test_underperformance_against_strong_opposition_is_softened(self):
        adjusted, factor = condition_process_evidence(-1.0, 1.40)
        self.assertGreater(adjusted, -1.0)
        self.assertLess(factor, 1.0)

    def test_adjustment_is_bounded_for_extreme_context(self):
        positive, positive_factor = condition_process_evidence(1.5, 100.0)
        negative, negative_factor = condition_process_evidence(-1.5, 0.01)
        self.assertLessEqual(positive_factor, 1.15)
        self.assertLessEqual(negative_factor, 1.15)
        self.assertAlmostEqual(positive, 1.725)
        self.assertAlmostEqual(negative, -1.725)

    def test_neutral_opponent_keeps_evidence_unchanged(self):
        adjusted, factor = condition_process_evidence(0.8, 1.0)
        self.assertEqual(adjusted, 0.8)
        self.assertEqual(factor, 1.0)


if __name__ == "__main__":
    unittest.main()
