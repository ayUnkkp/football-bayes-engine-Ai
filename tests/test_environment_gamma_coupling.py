import unittest

from app import _build_match_env_states


class EnvironmentGammaCouplingTests(unittest.TestCase):
    def _weighted_multiplier_variance(self, states, side):
        mean = sum(weight * (mh if side == "home" else ma)
                   for weight, mh, ma, _ in states)
        return sum(weight * ((mh if side == "home" else ma) - mean) ** 2
                   for weight, mh, ma, _ in states)

    def test_gamma_controls_environment_spread(self):
        low = _build_match_env_states(1.75, 0.95, 0.08, 0.62)
        high = _build_match_env_states(1.75, 0.95, 0.55, 0.62)
        self.assertGreater(self._weighted_multiplier_variance(high, "home"),
                           self._weighted_multiplier_variance(low, "home"))
        self.assertGreater(self._weighted_multiplier_variance(high, "away"),
                           self._weighted_multiplier_variance(low, "away"))

    def test_environment_mixture_preserves_expected_lambdas(self):
        states = _build_match_env_states(1.75, 0.95, 0.42, 0.62)
        self.assertAlmostEqual(sum(x[0] for x in states), 1.0, places=10)
        self.assertAlmostEqual(sum(w * mh for w, mh, _, _ in states), 1.0, places=10)
        self.assertAlmostEqual(sum(w * ma for w, _, ma, _ in states), 1.0, places=10)

    def test_gamma_does_not_change_environment_selection_weights(self):
        low = _build_match_env_states(1.75, 0.95, 0.08, 0.62)
        high = _build_match_env_states(1.75, 0.95, 0.55, 0.62)
        self.assertEqual([x[0] for x in low], [x[0] for x in high])


if __name__ == "__main__":
    unittest.main()
