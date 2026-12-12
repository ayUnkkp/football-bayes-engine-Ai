import unittest
from types import SimpleNamespace

from lead_fragility import lead_fragility_features


class LeadFragilityTests(unittest.TestCase):
    def state(self, score_state="EVEN", pressure=0.0, quality=0.0, spd=0.0, counter=0.0):
        return SimpleNamespace(
            score_state=score_state, d_pressure=pressure, q_quality=quality,
            spd=spd, c_counter=counter,
        )

    def test_trailing_side_gets_boost_against_fragile_one_goal_lead(self):
        result = lead_fragility_features(
            75, self.state(), self.state("LEADING_1", 0.8, 0.8, 1.0),
            {"defensive_vulnerability_a": 0.8},
            pressure_warning_self=0.1, pressure_warning_opp=0.9,
        )
        self.assertGreater(result["hazard_multiplier"], 1.0)

    def test_stable_lead_does_not_get_mechanical_boost(self):
        result = lead_fragility_features(
            75, self.state(), self.state("LEADING_1"),
            {"defensive_vulnerability_a": 0.0},
        )
        self.assertEqual(result["hazard_multiplier"], 1.0)

    def test_counter_threat_offsets_leader_penalty(self):
        a = lead_fragility_features(
            75, self.state("LEADING_1", 0.8, 0.8, 1.0, 0.0), self.state(), {}
        )
        b = lead_fragility_features(
            75, self.state("LEADING_1", 0.8, 0.8, 1.0, 1.0), self.state(), {}
        )
        self.assertGreater(b["hazard_multiplier"], a["hazard_multiplier"])

    def test_no_lead_is_neutral(self):
        result = lead_fragility_features(70, self.state(), self.state(), {})
        self.assertEqual(result["hazard_multiplier"], 1.0)


if __name__ == "__main__":
    unittest.main()
