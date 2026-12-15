import unittest

from app import (
    build_player_profile,
    calculate_live_lineup_strength,
    _lineup_absolute_quality_log_rate_adjustment,
)


class LineupPlayerProfilePositionTests(unittest.TestCase):
    def make_profile(self, position):
        return build_player_profile(
            raw_tag="Example Player",
            frequent_starters=[],
            player_data={
                "position": position,
                "reliability": 0.1,
                "attack": 1.0,
                "defense": 1.0,
                "creation": 1.0,
                "finishing": 1.0,
                "progression": 1.0,
            },
        )

    def test_archived_position_is_used_when_lineup_tag_has_no_position(self):
        forward = self.make_profile("CF-R")
        defender = self.make_profile("CD-L")
        self.assertEqual(forward.pos, "FW")
        self.assertEqual(defender.pos, "CB")
        self.assertGreater(forward.attack, defender.attack)
        self.assertGreater(defender.defense, forward.defense)

    def test_attacking_and_defensive_midfield_roles_are_distinguished(self):
        attacking = self.make_profile("AM-R")
        defensive = self.make_profile("DM-L")
        self.assertEqual(attacking.pos, "AM")
        self.assertEqual(defensive.pos, "DM")
        self.assertGreater(attacking.creation, defensive.creation)
        self.assertGreater(defensive.defense, attacking.defense)

    def test_goalkeeper_and_wide_forward_codes_are_normalized(self):
        goalkeeper = self.make_profile("G")
        right_forward = self.make_profile("RF")
        self.assertEqual(goalkeeper.pos, "GK")
        self.assertEqual(right_forward.pos, "FW")




class CrossTeamLineupAbsoluteQualityTests(unittest.TestCase):
    def make_report(self, prefix, score, profile_count=11):
        starters = [f"{prefix} Player {index}" for index in range(11)]
        profiles = {}
        for name in starters[:profile_count]:
            profiles[name.lower().replace(" ", "")] = {
                "position": "MF",
                "attack": score,
                "defense": score,
                "creation": score,
                "finishing": score,
                "progression": score,
                "reliability": 0.80,
                "minutes": 2400,
            }
        return calculate_live_lineup_strength(
            starters=starters,
            bench=[],
            all_events=[],
            side_key="HOME",
            minute=0,
            rotated_count=0,
            frequent_starters=[],
            frequent_starter_tags=starters,
            player_profiles=profiles,
        )

    def test_stronger_observed_xi_has_higher_absolute_quality_indices(self):
        strong = self.make_report("Strong", 1.10)
        weak = self.make_report("Weak", 0.55)
        self.assertGreater(strong.absolute_attack_index, weak.absolute_attack_index)
        self.assertGreater(strong.absolute_defense_index, weak.absolute_defense_index)
        self.assertGreater(strong.absolute_attack_confidence, 0.0)
        self.assertEqual(strong.absolute_attack_players, 11)
        self.assertEqual(strong.absolute_defense_players, 11)

    def test_absolute_quality_adjustment_moves_lambda_toward_stronger_matchup(self):
        strong = self.make_report("Strong", 1.10)
        weak = self.make_report("Weak", 0.55)
        strong_side_log = _lineup_absolute_quality_log_rate_adjustment(strong, weak)
        weak_side_log = _lineup_absolute_quality_log_rate_adjustment(weak, strong)
        self.assertGreater(strong_side_log, 0.0)
        self.assertLess(weak_side_log, 0.0)
        self.assertAlmostEqual(strong_side_log, -weak_side_log, places=5)
        self.assertLessEqual(abs(strong_side_log), 0.08)

    def test_equal_observed_xi_quality_does_not_create_a_directional_adjustment(self):
        first = self.make_report("First", 1.00)
        second = self.make_report("Second", 1.00)
        self.assertAlmostEqual(_lineup_absolute_quality_log_rate_adjustment(first, second), 0.0, places=5)
        self.assertAlmostEqual(_lineup_absolute_quality_log_rate_adjustment(second, first), 0.0, places=5)

    def test_missing_or_sparse_player_profiles_remain_neutral(self):
        missing = self.make_report("Unknown", 1.30, profile_count=0)
        sparse = self.make_report("Sparse", 1.30, profile_count=2)
        self.assertEqual(missing.absolute_attack_index, 1.0)
        self.assertEqual(missing.absolute_defense_index, 1.0)
        self.assertEqual(missing.absolute_attack_confidence, 0.0)
        self.assertEqual(sparse.absolute_attack_index, 1.0)
        self.assertEqual(sparse.absolute_attack_confidence, 0.0)
        self.assertAlmostEqual(_lineup_absolute_quality_log_rate_adjustment(missing, sparse), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
