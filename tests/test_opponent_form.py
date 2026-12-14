import unittest
from datetime import datetime, timezone

from app import compute_context_weighted_form_stats, estimate_match_openness_and_uncertainty
from global_elo import historical_match_snapshot_key


class OpponentAwareRecentFormTests(unittest.TestCase):
    def _match(self):
        return [{
            "gf": 2, "ga": 2,
            "dt": datetime(2026, 12, 10, 18, 0, tzinfo=timezone.utc),
            "slug": "esp.copa_del_rey",
            "is_home": True,
            "opp_name": "Opponent FC",
            "team_name": "Home FC",
            "line": "Opponent FC",
        }]

    def _form(self, elo_record=None, include_snapshot=True):
        elo_data = {"teams": {"opponent fc": elo_record}} if elo_record else {"teams": {}}
        if include_snapshot and elo_record:
            key = historical_match_snapshot_key(
                datetime(2026, 12, 10, 18, 0, tzinfo=timezone.utc),
                "Home FC", "Opponent FC",
            )
            elo_data["match_snapshots"] = {
                key: {"home": {"rating": 1500, "matches": 10,
                               "last_match_at": "2026-12-09T12:00:00+00:00"},
                      "away": elo_record}
            }
        ratings = {"_global_elo": elo_data}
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
            "last_match_at": "2026-12-09T12:00:00+00:00",
        })
        neutral = self._form()
        self.assertGreater(strong["avg_gf"], neutral["avg_gf"])
        self.assertLess(strong["avg_ga"], neutral["avg_ga"])
        self.assertEqual(strong["global_elo_opponents_used"], 1)

    def test_weak_opponent_reduces_goal_credit_and_increases_concession_penalty(self):
        weak = self._form({
            "rating": 1200, "matches": 120,
            "last_match_at": "2026-12-09T12:00:00+00:00",
        })
        neutral = self._form()
        self.assertLess(weak["avg_gf"], neutral["avg_gf"])
        self.assertGreater(weak["avg_ga"], neutral["avg_ga"])

    def test_current_elo_is_not_used_when_historical_snapshot_is_missing(self):
        current_strong = self._form({
            "rating": 1900, "matches": 200,
            "last_match_at": "2026-12-13T12:00:00+00:00",
        }, include_snapshot=False)
        self.assertEqual(current_strong["global_elo_opponents_used"], 0)
        self.assertEqual(current_strong["global_elo_snapshot_matches_used"], 0)
        self.assertEqual(current_strong["avg_gf"], 2.0)
        self.assertEqual(current_strong["avg_ga"], 2.0)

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
