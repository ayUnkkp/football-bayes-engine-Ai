import unittest

from bayesian_evidence import reconcile_delayed_goal_sot


class DelayedGoalEvidenceTests(unittest.TestCase):
    def test_sot_is_temporarily_tracked_as_unresolved_creation(self):
        out = reconcile_delayed_goal_sot({}, "h", 1, 0, 0.105, 0.65)
        self.assertAlmostEqual(out["new_creation_sot"], 1.0)
        self.assertAlmostEqual(out["pending_sot"], 1.0)
        self.assertAlmostEqual(out["pending_xg"], 0.105)
        self.assertAlmostEqual(out["pending_weighted_xg"], 0.06825)
        self.assertEqual(out["correction_xg"], 0.0)

    def test_goal_arriving_with_sot_is_not_creation_evidence(self):
        out = reconcile_delayed_goal_sot({}, "h", 1, 1, 0.105, 0.65)
        self.assertEqual(out["new_creation_sot"], 0.0)
        self.assertEqual(out["pending_sot"], 0.0)
        self.assertEqual(out["correction_xg"], 0.0)

    def test_late_goal_retracts_prior_creation_evidence_once(self):
        prior = {
            "bayes_pending_creation_sot_h": 1,
            "bayes_pending_creation_xg_h": 0.105,
            "bayes_pending_creation_weighted_xg_h": 0.06825,
        }
        first = reconcile_delayed_goal_sot(prior, "h", 0, 1, 0.105, 0.65)
        self.assertAlmostEqual(first["correction_xg"], 0.105)
        self.assertAlmostEqual(first["correction_weighted_xg"], 0.06825)
        self.assertEqual(first["pending_sot"], 0.0)
        next_meta = {
            "bayes_pending_creation_sot_h": first["pending_sot"],
            "bayes_pending_creation_xg_h": first["pending_xg"],
            "bayes_pending_creation_weighted_xg_h": first["pending_weighted_xg"],
        }
        second = reconcile_delayed_goal_sot(next_meta, "h", 0, 0, 0.105, 0.65)
        self.assertEqual(second["correction_xg"], 0.0)
        self.assertEqual(second["correction_weighted_xg"], 0.0)

    def test_late_goal_reclassifies_only_available_pending_sot(self):
        prior = {
            "bayes_pending_creation_sot_a": 1,
            "bayes_pending_creation_xg_a": 0.105,
            "bayes_pending_creation_weighted_xg_a": 0.03675,
        }
        out = reconcile_delayed_goal_sot(prior, "a", 0, 2, 0.105, 0.35)
        self.assertAlmostEqual(out["correction_xg"], 0.105)
        self.assertAlmostEqual(out["correction_weighted_xg"], 0.03675)
        self.assertEqual(out["pending_sot"], 0.0)


if __name__ == "__main__":
    unittest.main()
