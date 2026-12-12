import unittest

from app import _red_card_events_from_snaps, compute_updated_ratings_pair


def ratings():
    return {
        "Home FC": {"team_name": "Home FC", "attack_strength": 1.0, "defense_weakness": 1.0, "matches_learned": 5},
        "Away FC": {"team_name": "Away FC", "attack_strength": 1.0, "defense_weakness": 1.0, "matches_learned": 5},
    }


class RedCardLearningTests(unittest.TestCase):
    def test_red_card_event_extracts_side_and_observed_minute(self):
        snaps = [{
            "top_scores": {
                "_dfis_meta": {
                    "new_events": [
                        {"uid": "rc1", "type": "red_card", "side_key": "AWAY", "clock": "23+2'"},
                        {"uid": "rc1", "type": "red_card", "side_key": "AWAY", "clock": "23+2'"},
                    ]
                }
            }
        }]
        events = _red_card_events_from_snaps(snaps)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["side_key"], "AWAY")
        self.assertEqual(events[0]["minute"], 25.0)

    def test_early_red_card_reduces_learning_more_than_late_red_card(self):
        early = [{"side_key": "HOME", "minute": 20.0, "clock": "20'"}]
        late = [{"side_key": "HOME", "minute": 80.0, "clock": "80'"}]
        home_early, away_early = compute_updated_ratings_pair(
            "Home FC", "Away FC", "英超", 1.4, 1.1, 1, 1, ratings(),
            has_red_card=True, red_card_events=early,
        )
        home_late, away_late = compute_updated_ratings_pair(
            "Home FC", "Away FC", "英超", 1.4, 1.1, 1, 1, ratings(),
            has_red_card=True, red_card_events=late,
        )
        home_early_rel = home_early["last_match_learning_context"]["red_card_learning_reliability"]
        away_early_rel = away_early["last_match_learning_context"]["red_card_learning_reliability"]
        home_late_rel = home_late["last_match_learning_context"]["red_card_learning_reliability"]
        away_late_rel = away_late["last_match_learning_context"]["red_card_learning_reliability"]
        self.assertLess(home_early_rel, home_late_rel)
        self.assertLess(away_early_rel, away_late_rel)
        self.assertLess(home_early_rel, away_early_rel)

    def test_unknown_red_card_minute_is_not_invented(self):
        home, away = compute_updated_ratings_pair(
            "Home FC", "Away FC", "英超", 1.4, 1.1, 1, 1, ratings(),
            has_red_card=True,
            red_card_events=[{"side_key": "HOME", "minute": None, "clock": ""}],
        )
        self.assertEqual(
            home["last_match_learning_context"]["red_card_learning_reliability"], 0.65
        )
        self.assertEqual(
            away["last_match_learning_context"]["red_card_learning_reliability"], 0.65
        )


if __name__ == "__main__":
    unittest.main()
