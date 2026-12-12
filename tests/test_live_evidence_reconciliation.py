import unittest

from bayesian_evidence import (\n    reconcile_cumulative_counter, reconcile_delayed_goal_sot, reconcile_shot_sot_counters,\n)


class CumulativeCounterTests(unittest.TestCase):
    def test_missing_counter_preserves_last_valid_baseline(self):
        self.assertEqual(reconcile_cumulative_counter(None, 8), (0.0, 8.0, "MISSING_PRESERVED"))

    def test_counter_resumes_from_preserved_baseline_without_replay(self):
        _, baseline, _ = reconcile_cumulative_counter(None, 8)
        self.assertEqual(reconcile_cumulative_counter(12, baseline), (4.0, 12.0, "UPDATED"))

    def test_counter_reset_rebases_without_negative_delta(self):
        self.assertEqual(reconcile_cumulative_counter(2, 9), (0.0, 2.0, "COUNTER_RESET_REBASED"))

    def test_invalid_counter_is_missing(self):
        self.assertEqual(reconcile_cumulative_counter(float("nan"), 4), (0.0, 4.0, "MISSING_PRESERVED"))


    def test_sot_ahead_of_shots_is_not_counted_again_after_counter_catches_up(self):
        first = reconcile_shot_sot_counters(0, 2, 0)
        self.assertEqual(first, {"non_sot_shots": 0.0, "unpaired_sot": 2.0})
        second = reconcile_shot_sot_counters(2, 0, first["unpaired_sot"])
        self.assertEqual(second, {"non_sot_shots": 0.0, "unpaired_sot": 0.0})

    def test_new_non_target_shot_is_counted_after_existing_sot_backlog(self):
        out = reconcile_shot_sot_counters(3, 0, 2)
        self.assertEqual(out, {"non_sot_shots": 1.0, "unpaired_sot": 0.0})


class BidirectionalGoalSotTests(unittest.TestCase):
    def test_goal_before_sot_is_matched_when_sot_arrives_later(self):
        first = reconcile_delayed_goal_sot({}, "h", 0, 1, 0.105, 0.65)
        self.assertEqual(first["pending_goals"], 1)
        second = reconcile_delayed_goal_sot({
            "bayes_pending_goal_count_h": first["pending_goals"]
        }, "h", 1, 0, 0.105, 0.65)
        self.assertEqual(second["new_creation_sot"], 0)
        self.assertEqual(second["delayed_goal_sot"], 1)
        self.assertEqual(second["pending_goals"], 0)

    def test_sot_before_goal_is_retracted_when_goal_arrives_later(self):
        first = reconcile_delayed_goal_sot({}, "a", 1, 0, 0.105, 0.65)
        second = reconcile_delayed_goal_sot({
            "bayes_pending_creation_sot_a": first["pending_sot"],
            "bayes_pending_creation_xg_a": first["pending_xg"],
            "bayes_pending_creation_weighted_xg_a": first["pending_weighted_xg"],
        }, "a", 0, 1, 0.105, 0.65)
        self.assertAlmostEqual(second["correction_xg"], 0.105)
        self.assertEqual(second["pending_sot"], 0)

    def test_same_tick_goal_and_sot_are_not_creation_evidence(self):
        out = reconcile_delayed_goal_sot({}, "h", 1, 1, 0.105, 0.65)
        self.assertEqual(out["new_creation_sot"], 0)
        self.assertEqual(out["pending_goals"], 0)

    def test_old_pending_goal_and_new_sot_match_before_new_creation(self):
        out = reconcile_delayed_goal_sot({
            "bayes_pending_goal_count_h": 1
        }, "h", 2, 0, 0.105, 0.65)
        self.assertEqual(out["delayed_goal_sot"], 1)
        self.assertEqual(out["new_creation_sot"], 1)
        self.assertEqual(out["pending_goals"], 0)


if __name__ == "__main__":
    unittest.main()
