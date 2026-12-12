from copy import deepcopy
import unittest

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


if __name__ == "__main__":
    unittest.main()
