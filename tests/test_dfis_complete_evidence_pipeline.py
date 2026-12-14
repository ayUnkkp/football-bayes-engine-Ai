from copy import deepcopy
import unittest

from app import _apply_probability_calibration_to_joint, _weighted_process_evidence
from ml_engine import (
    _feature_schema,
    apply_probability_calibrator,
    feature_vector,
    train_probability_calibrator,
    train_residual_model,
)


def prematch_example():
    return {
        "league": "eng.1",
        "ml_base_lambda_h": 1.65,
        "ml_base_lambda_a": 1.10,
        "opponent_matchup": {
            "home_attack_effective": 1.08,
            "home_recent_attack_factor": 1.04,
            "head_to_head_reliability": 0.3,
            "home_discipline_profile": {"yellow_per_match": 1.8, "red_per_match": 0.05},
            "pre_match_context": {
                "home_lineup_context": {
                    "available": True,
                    "confidence": "observed",
                    "own_lineup": {
                        "attack_index": 1.04,
                        "creation_index": 1.02,
                        "strength_index": 1.03,
                        "starter_count": 11,
                    },
                },
                "away_lineup_context": {"available": False},
                "home_schedule": {"available": True, "rest_days": 0, "matches_last_7d": 2},
                "away_schedule": {"available": False},
                "home_attack_style": {"available": True, "index": 1.03, "reliability": 0.4, "matches": 12},
                "away_attack_style": {"available": False},
                "match_importance": {"available": False},
                "injury_context": {"available": True, "home": {"count": 2}, "away": {"count": 0}},
                "lineup_confirmed": True,
            },
        },
    }


class CompleteFeaturePipelineTests(unittest.TestCase):
    def test_observed_zero_is_not_missing(self):
        example = prematch_example()
        values, names = _feature_schema(example)
        index = names.index("home_rest_days")
        self.assertEqual(values[index], 0.0)
        self.assertEqual(values[index + 1], 0.0)

        example["opponent_matchup"]["pre_match_context"]["home_schedule"]["rest_days"] = None
        values_missing, _ = _feature_schema(example)
        self.assertEqual(values_missing[index], 0.0)
        self.assertEqual(values_missing[index + 1], 1.0)

    def test_shot_accuracy_is_not_counted_twice_in_process_composite(self):
        parts = {
            "shot_volume": 0.25,
            "shots_on_target": 0.40,
            "possession": 0.10,
        }
        base = _weighted_process_evidence(parts)
        with_duplicate_accuracy = _weighted_process_evidence({
            **parts,
            "shot_accuracy": 1.5,
        })
        self.assertNotEqual(base, 0.0)
        self.assertAlmostEqual(base, with_duplicate_accuracy, places=12)

    def test_training_and_inference_feature_schema_dimensions_match(self):
        archived = prematch_example()
        training_values, training_names = _feature_schema(archived)
        inference = {
            "league": archived["league"],
            "ml_base_lambda_h": archived["ml_base_lambda_h"],
            "ml_base_lambda_a": archived["ml_base_lambda_a"],
            "opponent_matchup": deepcopy(archived["opponent_matchup"]),
        }
        inference_values, inference_names = _feature_schema(inference)
        self.assertEqual(training_names, inference_names)
        self.assertEqual(len(training_values), len(inference_values))

    def test_postmatch_fields_cannot_leak_into_prematch_feature_vector(self):
        first = prematch_example()
        second = deepcopy(first)
        second.update({
            "goals_h": 5, "goals_a": 0, "actual_outcome": "H",
            "shots_h": 28, "sot_h": 14,
            "red_card_events": [{"side_key": "AWAY", "minute": 12}],
            "proxy_xg_h": 4.7,
            "comeback_momentum_snapshots": [{"momentum_multiplier_h": 1.2}],
        })
        self.assertEqual(feature_vector(first), feature_vector(second))

    def test_residual_model_stays_off_below_safe_sample_threshold(self):
        rows = []
        example = prematch_example()
        for i in range(120):
            feature = deepcopy(example)
            feature.update({
                "goals_h": 1 + (i % 3), "goals_a": i % 2,
                "ml_base_lambda_h": 1.65, "ml_base_lambda_a": 1.10,
            })
            rows.append({
                "match_date": f"2026-01-{(i % 28) + 1:02d}",
                "league": "eng.1", "feature_data": feature,
            })
        model = train_residual_model(rows)
        self.assertFalse(model["enabled"])
        self.assertEqual(model["reason"], "insufficient_samples")

    def test_probability_calibrator_noops_when_not_trained(self):
        model = train_probability_calibrator([])
        calibrated, diagnostics = apply_probability_calibrator(model, [0.5, 0.25, 0.25])
        self.assertEqual(calibrated, [0.5, 0.25, 0.25])
        self.assertFalse(diagnostics["applied"])

    def test_1x2_calibration_preserves_joint_mass_and_zero_goal_marginals(self):
        matrix = {"1-0": 0.21, "2-0": 0.19, "0-0": 0.24, "1-1": 0.01, "0-1": 0.10}
        tail = {
            "tail_home_8plus": 0.10, "tail_away_8plus": 0.10,
            "tail_joint_8plus": 0.05, "tail_other_overflow": 0.25,
            "tail_home_win": 0.10, "tail_draw": 0.05, "tail_away_win": 0.10,
            "tail_joint_home_win": 0.0, "tail_joint_draw": 0.05,
            "tail_joint_away_win": 0.0, "tail_matrix_0_7": 0.75,
            "overflow_scorelines": {"8-0": 0.10, "0-8": 0.10, "8-8": 0.05},
            "home_zero_goals_draw_component": 0.24,
            "home_zero_goals_away_win_component": 0.10,
            "away_zero_goals_home_win_component": 0.40,
            "away_zero_goals_draw_component": 0.24,
            "prob_home_zero_goals": 0.34, "prob_away_zero_goals": 0.64,
            "most_likely_score": "0-0", "most_likely_score_probability": 0.24,
        }
        calibrator = {
            "enabled": True, "version": "DFIS-1X2-temp-prior-calibration-v1",
            "sample_count": 250, "temperature": 1.0, "bias": [0.2, 0.0, -0.2],
            "validation_improvement": 0.02,
        }
        ph, pd, pa, adjusted_matrix, adjusted_tail, diagnostics = _apply_probability_calibration_to_joint(
            0.50, 0.30, 0.20, matrix, tail, calibrator
        )
        self.assertTrue(diagnostics["applied"])
        home_mass = sum(v for k, v in adjusted_matrix.items()
                        if int(k.split("-")[0]) > int(k.split("-")[1])) + adjusted_tail["tail_home_win"]
        draw_mass = sum(v for k, v in adjusted_matrix.items()
                        if int(k.split("-")[0]) == int(k.split("-")[1])) + adjusted_tail["tail_draw"]
        away_mass = sum(v for k, v in adjusted_matrix.items()
                        if int(k.split("-")[0]) < int(k.split("-")[1])) + adjusted_tail["tail_away_win"]
        self.assertAlmostEqual(home_mass, ph, places=6)
        self.assertAlmostEqual(draw_mass, pd, places=6)
        self.assertAlmostEqual(away_mass, pa, places=6)
        total_mass = sum(adjusted_matrix.values()) + sum(adjusted_tail["overflow_scorelines"].values())
        self.assertAlmostEqual(total_mass, 1.0, places=6)
        self.assertAlmostEqual(
            adjusted_tail["prob_home_zero_goals"],
            adjusted_tail["home_zero_goals_draw_component"]
            + adjusted_tail["home_zero_goals_away_win_component"],
            places=8,
        )
        self.assertEqual(adjusted_tail["most_likely_score"], "1-0")


if __name__ == "__main__":
    unittest.main()
