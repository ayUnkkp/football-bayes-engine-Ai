import unittest

from tactical_matchup import (
    build_tactical_matchup_context,
    build_tactical_matchup_learning_record,
)


def archive_row(match_id, date, home, away, shots_h=18, shots_a=8,
                sot_h=7, sot_a=3, xg_h=1.6, xg_a=0.7,
                corners_h=6, corners_a=3, poss_h=58, poss_a=42):
    return {
        "match_id": match_id,
        "match_date": date,
        "league": "Test League",
        "home_team": home,
        "away_team": away,
        "feature_data": {
            "shots_h": shots_h, "shots_a": shots_a,
            "sot_h": sot_h, "sot_a": sot_a,
            "proxy_xg_h": xg_h, "proxy_xg_a": xg_a,
            "corners_h": corners_h, "corners_a": corners_a,
            "possession_h": poss_h, "possession_a": poss_a,
            "pass_pct_h": 86, "pass_pct_a": 77,
            "offsides_h": 2, "offsides_a": 1,
            "goals_h": 2, "goals_a": 1,
            "red_h": 0, "red_a": 0,
            "red_card_events": [],
        },
    }


class TacticalMatchupTests(unittest.TestCase):
    def make_history(self):
        rows = []
        for i in range(1, 11):
            day = f"2026-12-{i:02d}T18:00:00+00:00"
            if i % 2:
                rows.append(archive_row(
                    f"home-{i}", day, "Home Alpha", f"Opponent {i}",
                    shots_h=20 + i, shots_a=7 + i % 3,
                    sot_h=8, sot_a=2, xg_h=1.8, xg_a=0.6,
                    corners_h=7, corners_a=2,
                ))
            else:
                rows.append(archive_row(
                    f"away-{i}", day, f"Opponent {i}", "Away Beta",
                    shots_h=7 + i % 3, shots_a=9 + i,
                    sot_h=2, sot_a=4, xg_h=0.6, xg_a=1.0,
                    corners_h=2, corners_a=5,
                ))
        return rows

    def test_profiles_use_only_matches_strictly_before_target_kickoff(self):
        rows = self.make_history()
        rows.append(archive_row(
            "same-kickoff", "2026-12-12T20:00:00+00:00",
            "Home Alpha", "Other Same Day",
        ))
        rows.append(archive_row(
            "future", "2026-12-13T20:00:00+00:00",
            "Other Future", "Away Beta",
        ))
        result = build_tactical_matchup_context(
            "Home Alpha", "Away Beta", "Test League",
            "2026-12-12T20:00:00+00:00", rows,
            target_match_id="same-kickoff",
        )
        self.assertEqual(result["home"]["matches_used"], 5)
        self.assertEqual(result["away"]["matches_used"], 5)
        self.assertTrue(result["home"]["available"])
        self.assertTrue(result["away"]["available"])
        self.assertEqual(result["prediction_effect"]["applied"], False)
        self.assertEqual(result["prediction_effect"]["lambda_home_delta"], 0.0)
        self.assertEqual(result["prediction_effect"]["lambda_away_delta"], 0.0)

    def test_two_directions_are_independently_computed(self):
        result = build_tactical_matchup_context(
            "Home Alpha", "Away Beta", "Test League",
            "2026-12-12T20:00:00+00:00", self.make_history(),
        )
        self.assertTrue(result["home_attack_vs_away_defence"]["available"])
        self.assertTrue(result["away_attack_vs_home_defence"]["available"])
        self.assertIn(
            "shot_volume_vs_shots_allowed",
            result["home_attack_vs_away_defence"]["components"],
        )
        self.assertNotEqual(
            result["home_attack_vs_away_defence"]["components"]["shot_volume_vs_shots_allowed"]["attack_z"],
            result["away_attack_vs_home_defence"]["components"]["shot_volume_vs_shots_allowed"]["attack_z"],
        )

    def test_sparse_history_remains_unavailable_and_neutral(self):
        result = build_tactical_matchup_context(
            "New Team A", "New Team B", "Test League",
            "2026-12-12T20:00:00+00:00", self.make_history(),
        )
        self.assertFalse(result["home"]["available"])
        self.assertFalse(result["away"]["available"])
        self.assertEqual(result["status"], "collecting_history")
        self.assertFalse(result["prediction_effect"]["applied"])

    def test_learning_record_stores_residual_labels_without_applying_them(self):
        matchup = build_tactical_matchup_context(
            "Home Alpha", "Away Beta", "Test League",
            "2026-12-12T20:00:00+00:00", self.make_history(),
        )
        record = build_tactical_matchup_learning_record(
            {"tactical_matchup": matchup},
            goals_home=2, goals_away=0,
            lambda_home=1.5, lambda_away=1.0,
        )
        self.assertIsNotNone(record["labels"]["home_attack_residual_z"])
        self.assertTrue(record["training_eligibility"]["home_attack"])
        self.assertTrue(record["training_eligibility"]["away_attack"])
        self.assertFalse(record["prediction_effect_applied"])

    def test_red_card_match_is_marked_confounded_for_future_training(self):
        matchup = build_tactical_matchup_context(
            "Home Alpha", "Away Beta", "Test League",
            "2026-12-12T20:00:00+00:00", self.make_history(),
        )
        record = build_tactical_matchup_learning_record(
            {"tactical_matchup": matchup},
            goals_home=2, goals_away=0,
            lambda_home=1.5, lambda_away=1.0,
            red_card_events=[{"side_key": "AWAY", "minute": 30}],
        )
        self.assertTrue(record["red_card_confounded"])
        self.assertFalse(record["training_eligibility"]["home_attack"])
        self.assertEqual(record["reason"], "red_card_match_requires_separate_treatment")


if __name__ == "__main__":
    unittest.main()
