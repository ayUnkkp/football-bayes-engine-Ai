import unittest
from datetime import datetime, timezone

from app import compute_context_weighted_form_stats, estimate_match_openness_and_uncertainty


class OpponentAwareRecentFormTests(unittest.TestCase):
    def _match(self):
        return [{
            "gf": 2, "ga": 2,
            "dt": datetime(2026, 12, 10, 18, 0, tzinfo=timezone.utc),
            "slug": "esp.copa_del_rey",
            "is_home": True,
            "opp_name": "Opponent FC",
            "line": "Opponent FC",
        }]

    def _form(self, elo_record=None):
        ratings = {"_global_elo": {"teams": {"opponent fc": elo_record}}} if elo_record else {}
        return compute_context_weighted_form_stats(
            self._match(),
            target_league_slug="esp.copa_del_rey",
            target_is_home=True,
            target_dt=datetime(2026, 12, 14, 20, 0, tzinfo=timezone.utc),
            ratings_map=ratings,
        )

    def test_strong_opponent_increases_goal_credit_and_reduces_concession_penalty(self):
        strong = self._form({
            "rating": 1800, "matches": 120,
            "last_match_at": "2026-12-12T12:00:00+00:00",
        })
        neutral = self._form()
        self.assertGreater(strong["avg_gf"], neutral["avg_gf"])
        self.assertLess(strong["avg_ga"], neutral["avg_ga"])
        self.assertEqual(strong["global_elo_opponents_used"], 1)

    def test_weak_opponent_reduces_goal_credit_and_increases_concession_penalty(self):
        weak = self._form({
            "rating": 1200, "matches": 120,
            "last_match_at": "2026-12-12T12:00:00+00:00",
        })
        neutral = self._form()
        self.assertLess(weak["avg_gf"], neutral["avg_gf"])
        self.assertGreater(weak["avg_ga"], neutral["avg_ga"])

    def test_moderate_expected_goals_prevent_recent_goal_spikes_from_saturating_openness(self):
        high_scoring_form = {
            "has_data": True, "avg_gf": 2.8, "avg_ga": 2.1,
        }
        score, _ = estimate_match_openness_and_uncertainty(
            league_slug="esp.copa_del_rey",
            league_cn="国王杯",
            home_team="Home",
            away_team="Away",
            home_form=high_scoring_form,
            away_form=high_scoring_form,
            expected_total_goals=2.75,
        )
        self.assertLess(score, 0.80)


if __name__ == "__main__":
    unittest.main()
