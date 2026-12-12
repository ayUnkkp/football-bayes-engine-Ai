import unittest

from app import build_player_profile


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


if __name__ == "__main__":
    unittest.main()
