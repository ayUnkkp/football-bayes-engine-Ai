import unittest

from global_elo import (
    apply_global_elo_lambda_adjustment,
    build_global_elo_ratings,
    merge_external_elo_results,
)


def make_match(day, home, away, hg, ag, league, competition_type="league", season="2024"):
    return {
        "kickoff_at": f"{day}T15:00:00+00:00",
        "home_team": home,
        "away_team": away,
        "home_score": hg,
        "away_score": ag,
        "league": league,
        "competition_type": competition_type,
        "season": season,
    }


class GlobalEloTests(unittest.TestCase):
    def setUp(self):
        rows = []
        for i in range(12):
            rows.append(make_match(
                f"2024-08-{i + 1:02d}", "Alpha FC", "Beta FC", 2, 0,
                "Premier League",
            ))
        self.elo = build_global_elo_ratings(rows)

    def test_chronological_results_separate_team_ratings(self):
        alpha = self.elo["teams"]["alpha fc"]
        beta = self.elo["teams"]["beta fc"]
        self.assertGreater(alpha["rating"], beta["rating"])
        self.assertEqual(alpha["matches"], 12)
        self.assertEqual(self.elo["matches_used"], 12)

    def test_elo_redistributes_but_does_not_inflate_total_lambda(self):
        result = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Alpha FC", "Beta FC", self.elo,
            target_date="2024-08-20T00:00:00+00:00",
        )
        self.assertTrue(result["diagnostics"]["applied"])
        self.assertGreater(result["lambda_home"], 1.50)
        self.assertLess(result["lambda_away"], 1.20)
        self.assertAlmostEqual(result["lambda_home"] + result["lambda_away"], 2.70, places=8)

    def test_unknown_team_does_not_receive_a_fabricated_rating(self):
        result = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Alpha FC", "Untracked Town", self.elo,
        )
        self.assertFalse(result["diagnostics"]["applied"])
        self.assertEqual(result["diagnostics"]["reason"], "team_not_in_historical_database")
        self.assertEqual(result["lambda_home"], 1.50)
        self.assertEqual(result["lambda_away"], 1.20)

    def test_historical_target_does_not_use_future_elo_results(self):
        result = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Alpha FC", "Beta FC", self.elo,
            target_date="2024-08-05T00:00:00+00:00",
        )
        self.assertFalse(result["diagnostics"]["applied"])
        self.assertEqual(
            result["diagnostics"]["reason"],
            "historical_target_would_use_future_elo_data",
        )
        self.assertEqual(result["lambda_home"], 1.50)
        self.assertEqual(result["lambda_away"], 1.20)

    def test_alias_resolves_to_existing_canonical_rating(self):
        data = dict(self.elo)
        data["aliases"] = {"alpha united": "alpha fc"}
        result = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Alpha United", "Beta FC", data,
            target_date="2024-08-20T00:00:00+00:00",
        )
        self.assertTrue(result["diagnostics"]["applied"])
        self.assertAlmostEqual(result["diagnostics"]["home_elo"], self.elo["teams"]["alpha fc"]["rating"], places=1)

    def test_existing_local_rating_shrinks_duplicate_elo_signal(self):
        unshrunk = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Alpha FC", "Beta FC", self.elo,
            target_date="2024-08-20T00:00:00+00:00",
        )
        shrunk = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Alpha FC", "Beta FC", self.elo,
            local_ratings={
                "Alpha FC": {"matches_learned": 30},
                "Beta FC": {"matches_learned": 30},
            },
            target_date="2024-08-20T00:00:00+00:00",
        )
        self.assertLess(
            abs(shrunk["diagnostics"]["lambda_log_shift"]),
            abs(unshrunk["diagnostics"]["lambda_log_shift"]),
        )

    def test_cross_league_offset_only_activates_after_european_link(self):
        rows = []
        for i in range(12):
            rows.append(make_match(
                f"2024-08-{i + 1:02d}", "Alpha FC", "Beta FC", 1, 0,
                "Premier League",
            ))
            rows.append(make_match(
                f"2024-08-{i + 1:02d}", "Gamma FC", "Delta FC", 0, 1,
                "La Liga",
            ))
        rows.append(make_match(
            "2024-09-01", "Alpha FC", "Gamma FC", 2, 0,
            "UEFA Champions League", "cup", "2024",
        ))
        linked = build_global_elo_ratings(rows)
        self.assertEqual(linked["cross_league_matches"], 1)
        self.assertGreater(
            linked["league_offsets"]["premier league"],
            linked["league_offsets"]["la liga"],
        )


class ExternalEloMergeTests(unittest.TestCase):
    def test_external_rows_are_canonicalized_and_use_end_of_day(self):
        existing = [make_match("2024-08-01", "Alpha FC", "Beta FC", 1, 0, "Premier League")]
        external = [{
            "kickoff_at": "2024-08-02T12:00:00+00:00",
            "home_team": "Alpha United",
            "away_team": "Gamma Town",
            "home_score": 2,
            "away_score": 1,
            "competition": "Segunda División",
            "competition_type": "league",
            "season": "2024-25",
        }]
        merged, stats = merge_external_elo_results(
            existing, external,
            aliases={"alpha united": "alpha fc"},
            canonical_names=["Alpha FC", "Beta FC"],
            as_of="2024-08-10T12:00:00+00:00",
        )
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[-1]["home_team"], "Alpha FC")
        self.assertEqual(merged[-1]["kickoff_at"], "2024-08-02T23:59:59+00:00")
        self.assertEqual(stats["external_rows_added"], 1)

    def test_external_duplicate_is_not_added_again(self):
        existing = [make_match("2024-08-02", "Alpha FC", "Beta FC", 2, 1, "Segunda División")]
        external = [{
            "kickoff_at": "2024-08-02T12:00:00+00:00",
            "home_team": "Alpha FC",
            "away_team": "Beta FC",
            "home_score": 2,
            "away_score": 1,
            "competition": "Segunda División",
            "competition_type": "league",
            "season": "2024-25",
        }]
        merged, stats = merge_external_elo_results(
            existing, external, as_of="2024-08-10T00:00:00+00:00",
        )
        self.assertEqual(len(merged), 1)
        self.assertEqual(stats["external_rows_duplicate"], 1)

    def test_external_same_day_and_future_results_are_excluded(self):
        external = [{
            "kickoff_at": "2024-08-10T12:00:00+00:00",
            "home_team": "Alpha FC",
            "away_team": "Beta FC",
            "home_score": 1,
            "away_score": 0,
            "competition": "Segunda División",
            "competition_type": "league",
            "season": "2024-25",
        }, {
            "kickoff_at": "2024-08-11T12:00:00+00:00",
            "home_team": "Gamma FC",
            "away_team": "Delta FC",
            "home_score": 1,
            "away_score": 1,
            "competition": "Segunda División",
            "competition_type": "league",
            "season": "2024-25",
        }]
        merged, stats = merge_external_elo_results(
            [], external, as_of="2024-08-10T13:00:00+00:00",
        )
        self.assertEqual(len(merged), 0)
        self.assertEqual(stats["external_rows_same_day_or_future"], 2)

class LeaguePairAndFreshnessTests(unittest.TestCase):
    def _linked_data(self):
        rows = []
        for i in range(12):
            day = f"2024-08-{i + 1:02d}"
            rows.append(make_match(day, "Alpha FC", "Beta FC", 1, 0, "Premier League"))
            rows.append(make_match(day, "Gamma FC", "Delta FC", 1, 0, "La Liga"))
            rows.append(make_match(day, "Epsilon FC", "Zeta FC", 1, 0, "Serie A"))
        for i in range(8):
            rows.append(make_match(
                f"2024-09-{i + 1:02d}", "Alpha FC", "Gamma FC", 2, 0,
                "Domestic Cup", "cup", "2024",
            ))
        rows.append(make_match(
            "2024-09-10", "Alpha FC", "Epsilon FC", 2, 0,
            "Domestic Cup", "cup", "2024",
        ))
        return build_global_elo_ratings(rows)

    def test_cross_league_confidence_uses_direct_pair_count(self):
        data = self._linked_data()
        self.assertEqual(
            data["league_pair_cross_games"]["la liga|premier league"], 8
        )
        self.assertEqual(
            data["league_pair_cross_games"]["premier league|serie a"], 1
        )
        self.assertEqual(data["league_cross_games"]["premier league"], 9)

    def test_current_division_mismatch_disables_stale_elo_prior(self):
        data = self._linked_data()
        result = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Alpha FC", "Gamma FC", data,
            target_date="2024-10-01T00:00:00+00:00",
            current_league_overrides={"Alpha FC": "championship"},
        )
        self.assertFalse(result["diagnostics"]["applied"])
        self.assertEqual(
            result["diagnostics"]["reason"],
            "current_league_differs_from_elo_history",
        )
        self.assertEqual(result["lambda_home"], 1.50)
        self.assertEqual(result["lambda_away"], 1.20)


if __name__ == "__main__":
    unittest.main()
