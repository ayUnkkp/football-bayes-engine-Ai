import unittest

from global_elo import (
    apply_global_elo_lambda_adjustment,
    build_global_elo_ratings,
    build_team_record_lookup,
    merge_external_elo_results,
    normalize_history_elo_results,
    global_elo_cache_needs_refresh,
    team_strength_factor_from_elo,
    _widest_league_bridge_support,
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


class GlobalEloCachePolicyTests(unittest.TestCase):
    def setUp(self):
        from datetime import datetime, timedelta, timezone
        self.now = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)
        self.ttl = timedelta(hours=3)
        self.debounce = timedelta(minutes=10)

    def test_cold_cache_builds_immediately(self):
        self.assertTrue(global_elo_cache_needs_refresh(
            self.now, None, None, None, self.ttl, self.debounce,
        ))

    def test_fresh_clean_cache_is_reused(self):
        self.assertFalse(global_elo_cache_needs_refresh(
            self.now, self.now - self.debounce, None, None,
            self.ttl, self.debounce,
        ))

    def test_dirty_cache_is_reused_during_debounce(self):
        self.assertFalse(global_elo_cache_needs_refresh(
            self.now, self.now - self.debounce, self.now - self.debounce / 2,
            None, self.ttl, self.debounce,
        ))

    def test_dirty_cache_refreshes_after_debounce(self):
        self.assertTrue(global_elo_cache_needs_refresh(
            self.now, self.now - self.debounce, self.now - self.debounce * 2,
            None, self.ttl, self.debounce,
        ))

    def test_expired_cache_refreshes_even_without_invalidation(self):
        self.assertTrue(global_elo_cache_needs_refresh(
            self.now, self.now - self.ttl, None, None,
            self.ttl, self.debounce,
        ))

    def test_failed_refresh_backoff_prevents_repeated_rebuilds(self):
        from datetime import timedelta
        self.assertFalse(global_elo_cache_needs_refresh(
            self.now, self.now - self.ttl * 2, self.now - self.debounce * 2,
            self.now + timedelta(minutes=2), self.ttl, self.debounce,
        ))


class GlobalEloTests(unittest.TestCase):
    def test_verified_tier_prior_is_not_shrunk_by_sparse_club_history(self):
        data = {
            "teams": {
                "reus fc reddis": {
                    "name": "Reus FC Reddis",
                    "rating": 1500.0,
                    "team_rating": 1500.0,
                    "league": "segunda federacion",
                    "matches": 0,
                    "last_match_at": None,
                    "league_last_match_at": None,
                },
                "real sociedad": {
                    "name": "Real Sociedad",
                    "rating": 1527.3,
                    "team_rating": 1527.3,
                    "league": "la liga",
                    "matches": 146,
                    "last_match_at": "2026-12-14T12:00:00+00:00",
                    "league_last_match_at": "2026-12-14T12:00:00+00:00",
                },
            },
            "league_offsets": {},
            "league_pair_cross_games": {},
        }
        result = apply_global_elo_lambda_adjustment(
            1.6396, 1.1865, "Reus FC Reddis", "Real Sociedad", data,
            target_date="2026-12-16T18:00:00+00:00",
            current_league_overrides={
                "Reus FC Reddis": "segunda federacion",
                "Real Sociedad": "la liga",
            },
            base_goal_diff_confidence=0.39,
        )
        diag = result["diagnostics"]
        self.assertTrue(diag["same_country_tier_pair"])
        self.assertEqual(diag["tier_prior_blend_policy"],
                         "verified_current_tier_pair_direct_bridge_support")
        self.assertGreater(diag["club_strength_blend_weight"], 0.50)
        self.assertGreater(diag["base_goal_diff_confidence"], 0.35)
        self.assertGreater(diag["tier_prior_conflict_discount"], 0.80)
        self.assertLess(diag["target_goal_difference"], -0.80)
        self.assertLess(result["lambda_home"], result["lambda_away"])

    def test_french_fifth_tier_host_does_not_get_neutral_elo_against_ligue1_visitor(self):
        result = apply_global_elo_lambda_adjustment(
            1.58, 1.25, "Riviera", "AS Monaco",
            elo_data={},
            local_ratings={},
            target_date="2026-12-20T17:30:00+00:00",
            current_league_overrides={
                "Riviera": "national 2 2026-27",
                "AS Monaco": "ligue 1",
            },
            home_advantage_goal_diff=0.34,
        )
        diag = result["diagnostics"]
        self.assertTrue(diag["same_country_tier_pair"])
        self.assertEqual(diag["domestic_tier_gap"], 4)
        self.assertEqual(diag["home_domestic_tier"], 5)
        self.assertEqual(diag["away_domestic_tier"], 1)
        self.assertEqual(diag["home_advantage_goal_diff_used"], 0.34)
        self.assertEqual(diag["adjustment_method"], "global_elo_tier_goal_difference")
        self.assertLess(result["lambda_home"], result["lambda_away"])

    def test_ligue3_host_and_ligue1_visitor_use_verified_current_tier_gap(self):
        result = apply_global_elo_lambda_adjustment(
            1.48, 1.18, "Valenciennes", "Lille",
            elo_data={},
            local_ratings={},
            target_date="2026-12-20T14:45:00+00:00",
            current_league_overrides={
                "Valenciennes": "national",
                "Lille": "ligue 1",
            },
            home_advantage_goal_diff=0.34,
        )
        diag = result["diagnostics"]
        self.assertTrue(diag["same_country_tier_pair"])
        self.assertEqual(diag["domestic_tier_gap"], 2)
        self.assertEqual(diag["home_domestic_tier"], 3)
        self.assertEqual(diag["away_domestic_tier"], 1)
        self.assertLess(result["lambda_home"], result["lambda_away"])

    def test_same_ligue3_tier_does_not_automatically_make_away_team_favourite(self):
        result = apply_global_elo_lambda_adjustment(
            1.52, 1.18, "FC Fleury 91", "US Concarneau",
            elo_data={},
            local_ratings={},
            target_date="2026-12-20T17:30:00+00:00",
            current_league_overrides={
                "FC Fleury 91": "national",
                "US Concarneau": "national",
            },
            home_advantage_goal_diff=0.34,
        )
        diag = result["diagnostics"]
        self.assertFalse(diag["same_country_tier_pair"])
        self.assertTrue(diag["same_league_strength_prior"])
        self.assertEqual(diag["domestic_tier_gap"], 0)
        self.assertGreater(result["lambda_home"], result["lambda_away"])

    def test_high_confidence_lower_tier_evidence_can_still_override_tier_prior(self):
        data = {
            "teams": {},
            "league_offsets": {},
            "league_pair_cross_games": {},
        }
        result = apply_global_elo_lambda_adjustment(
            2.20, 0.80, "Lower Tier Club", "Top Tier Club", data,
            target_date="2026-12-14T20:00:00+00:00",
            current_league_overrides={
                "Lower Tier Club": "primera federacion",
                "Top Tier Club": "la liga",
            },
            base_goal_diff_confidence=1.0,
        )
        diag = result["diagnostics"]
        self.assertTrue(diag["current_evidence_opposes_tier_prior"])
        self.assertEqual(diag["tier_prior_conflict_discount"], 0.25)
        self.assertLess(diag["club_strength_blend_weight"], 0.25)
        self.assertGreater(result["lambda_home"], result["lambda_away"])

    def test_sample_shrinkage_is_not_applied_twice_to_same_league_prior(self):
        import math

        data = {
            "teams": {
                "small sample": {
                    "name": "Small Sample", "rating": 1900.0, "team_rating": 1900.0,
                    "league": "la liga", "matches": 2,
                    "last_match_at": "2026-12-14T12:00:00+00:00",
                    "league_last_match_at": "2026-12-14T12:00:00+00:00",
                },
                "mature team": {
                    "name": "Mature Team", "rating": 1600.0, "team_rating": 1600.0,
                    "league": "la liga", "matches": 180,
                    "last_match_at": "2026-12-14T12:00:00+00:00",
                    "league_last_match_at": "2026-12-14T12:00:00+00:00",
                },
            },
            "league_offsets": {},
            "league_pair_cross_games": {},
        }
        result = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Small Sample", "Mature Team", data,
            target_date="2026-12-15T20:00:00+00:00",
            current_league_overrides={
                "Small Sample": "la liga", "Mature Team": "la liga",
            },
        )
        diag = result["diagnostics"]
        self.assertAlmostEqual(diag["home_elo_sample_reliability"], 2.0 / 14.0 * math.exp(-(32.0 / 24.0) / 900.0), places=4)
        self.assertAlmostEqual(diag["away_elo_sample_reliability"], 180.0 / 192.0 * math.exp(-(32.0 / 24.0) / 900.0), places=4)
        self.assertEqual(diag["pair_blend_confidence"], 1.0)
        self.assertGreater(diag["club_strength_blend_weight"], 0.45)
        self.assertLess(diag["home_elo"], 1600.0)
        self.assertLess(result["lambda_home"], 1.50)
        self.assertGreater(result["lambda_away"], 1.20)

    def test_low_sample_team_elo_is_shrunk_toward_global_league_baseline(self):
        import math

        data = {
            "teams": {
                "lower tier club": {
                    "name": "Lower Tier Club", "rating": 1900.0,
                    "team_rating": 1900.0, "league": "primera federacion",
                    "matches": 2,
                    "last_match_at": "2026-12-14T12:00:00+00:00",
                    "league_last_match_at": "2026-12-14T12:00:00+00:00",
                },
                "top tier club": {
                    "name": "Top Tier Club", "rating": 1600.0,
                    "team_rating": 1600.0, "league": "la liga",
                    "matches": 180,
                    "last_match_at": "2026-12-14T12:00:00+00:00",
                    "league_last_match_at": "2026-12-14T12:00:00+00:00",
                },
            },
            "league_offsets": {},
            "league_pair_cross_games": {},
        }
        result = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Lower Tier Club", "Top Tier Club", data,
            target_date="2026-12-15T20:00:00+00:00",
            current_league_overrides={
                "Lower Tier Club": "primera federacion",
                "Top Tier Club": "la liga",
            },
        )
        diag = result["diagnostics"]
        age_days = 32.0 / 24.0
        freshness = math.exp(-age_days / 900.0)
        low_reliability = 2.0 / 14.0 * freshness
        high_reliability = 180.0 / 192.0 * freshness
        self.assertAlmostEqual(diag["home_elo_sample_reliability"], low_reliability, places=4)
        self.assertAlmostEqual(diag["away_elo_sample_reliability"], high_reliability, places=4)
        expected_home_elo = 1500.0 + 400.0 * low_reliability
        expected_away_elo = 1500.0 + 100.0 * high_reliability
        self.assertAlmostEqual(diag["home_elo"], expected_home_elo, places=1)
        self.assertAlmostEqual(diag["away_elo"], expected_away_elo, places=1)
        self.assertLess(diag["home_elo"], 1600.0)
        self.assertTrue(diag["same_country_tier_pair"])
        self.assertLess(result["lambda_home"], 1.50)
        self.assertGreater(result["lambda_away"], 1.20)

    def test_short_name_resolves_unique_legal_suffix_elo_record(self):
        data = {
            "teams": {
                "arosa sc": {
                    "name": "Arosa SC", "rating": 1420.0, "team_rating": 1420.0,
                    "league": "segunda federacion", "matches": 42,
                    "last_match_at": "2026-12-13T12:00:00+00:00",
                    "league_last_match_at": "2026-12-13T12:00:00+00:00",
                },
                "atletico madrid": {
                    "name": "Atletico Madrid", "rating": 1810.0, "team_rating": 1810.0,
                    "league": "la liga", "matches": 180,
                    "last_match_at": "2026-12-13T12:00:00+00:00",
                    "league_last_match_at": "2026-12-13T12:00:00+00:00",
                },
            },
            "league_offsets": {},
            "league_pair_cross_games": {},
        }
        result = apply_global_elo_lambda_adjustment(
            1.41, 1.12, "Arosa", "Atletico Madrid", data,
            target_date="2026-12-15T20:00:00+00:00",
            current_league_overrides={
                "Arosa SC": "segunda federacion",
                "Atletico Madrid": "la liga",
            },
        )
        diag = result["diagnostics"]
        self.assertTrue(diag["applied"])
        self.assertEqual(diag["home_elo_record_source"], "global_elo")
        self.assertEqual(diag["away_elo_record_source"], "global_elo")
        self.assertEqual(diag["home_current_league"], "segunda federacion")
        self.assertEqual(diag["away_current_league"], "la liga")
        self.assertLess(result["lambda_home"], 1.41)
        self.assertGreater(result["lambda_away"], 1.12)

    def test_ambiguous_legal_suffix_core_does_not_merge_clubs(self):
        data = {
            "teams": {
                "arosa sc": {"name": "Arosa SC", "rating": 1500, "matches": 10},
                "arosa club": {"name": "Arosa Club", "rating": 1500, "matches": 10},
                "atletico madrid": {
                    "name": "Atletico Madrid", "rating": 1800, "league": "la liga",
                    "matches": 100, "last_match_at": "2026-12-12T12:00:00+00:00",
                    "league_last_match_at": "2026-12-12T12:00:00+00:00",
                },
            },
            "league_offsets": {},
            "league_pair_cross_games": {},
        }
        result = apply_global_elo_lambda_adjustment(
            1.4, 1.2, "Arosa", "Atletico Madrid", data,
            target_date="2026-12-15T20:00:00+00:00",
            current_league_overrides={
                "Atletico Madrid": "la liga",
            },
        )
        self.assertFalse(result["diagnostics"]["applied"])
        self.assertFalse(result["diagnostics"]["home_team_found"])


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

    def test_match_snapshot_preserves_source_key_fallback_as_string(self):
        row = make_match(
            "2024-08-01", "Alpha FC", "Beta FC", 2, 0, "Premier League"
        )
        row.pop("match_id", None)
        row["source_key"] = 98765

        data = build_global_elo_ratings([row])

        self.assertEqual(
            data["match_snapshots"]["2024-08-01|alpha fc|beta fc"]["match_id"],
            "98765",
        )

    def test_match_snapshots_capture_ratings_before_fixture_result(self):
        rows = [
            make_match("2024-08-01", "Alpha FC", "Beta FC", 2, 0, "Premier League"),
            make_match("2024-08-02", "Beta FC", "Gamma FC", 1, 1, "Premier League"),
        ]
        data = build_global_elo_ratings(rows)
        key = "2024-08-02|beta fc|gamma fc"
        snapshot = data["match_snapshots"][key]
        self.assertEqual(snapshot["home"]["matches"], 1)
        self.assertLess(snapshot["home"]["rating"], 1500.0)
        self.assertEqual(snapshot["home"]["last_match_at"], "2024-08-01T15:00:00+00:00")
        self.assertEqual(snapshot["away"]["matches"], 0)

    def test_match_snapshots_retain_recent_team_history_only(self):
        rows = [
            make_match(
                f"2024-08-{day:02d}", "Alpha FC", "Beta FC", 1, 0,
                "Premier League",
            )
            for day in range(1, 13)
        ]
        data = build_global_elo_ratings(rows)
        snapshots = data["match_snapshots"]
        self.assertEqual(len(snapshots), 8)
        self.assertNotIn("2024-08-01|alpha fc|beta fc", snapshots)
        self.assertIn("2024-08-05|alpha fc|beta fc", snapshots)
        self.assertIn("2024-08-12|alpha fc|beta fc", snapshots)

    def test_same_league_elo_prior_can_raise_favorite_goal_expectation(self):
        result = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Alpha FC", "Beta FC", self.elo,
            target_date="2024-08-20T00:00:00+00:00",
        )
        self.assertTrue(result["diagnostics"]["applied"])
        self.assertEqual(
            result["diagnostics"]["adjustment_method"],
            "global_elo_same_league_goal_difference",
        )
        self.assertTrue(result["diagnostics"]["same_league_strength_prior"])
        self.assertGreater(result["lambda_home"], 1.50)
        self.assertLess(result["lambda_away"], 1.20)
        self.assertGreater(result["diagnostics"]["total_goals_change"], 0.0)
        self.assertLess(result["diagnostics"]["total_goals_change"], 0.10)

    def test_same_league_large_elo_gap_moves_both_goal_means(self):
        data = {
            "teams": {
                "elite": {
                    "name": "Elite", "rating": 1840.0, "team_rating": 1840.0,
                    "league": "la liga", "matches": 180,
                    "last_match_at": "2026-12-12T12:00:00+00:00",
                    "league_last_match_at": "2026-12-12T12:00:00+00:00",
                },
                "underdog": {
                    "name": "Underdog", "rating": 1500.0, "team_rating": 1500.0,
                    "league": "la liga", "matches": 180,
                    "last_match_at": "2026-12-12T12:00:00+00:00",
                    "league_last_match_at": "2026-12-12T12:00:00+00:00",
                },
            },
            "league_offsets": {},
            "league_pair_cross_games": {},
        }
        result = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Elite", "Underdog", data,
            target_date="2026-12-14T20:00:00+00:00",
            current_league_overrides={"Elite": "la liga", "Underdog": "la liga"},
        )
        self.assertEqual(
            result["diagnostics"]["adjustment_method"],
            "global_elo_same_league_goal_difference",
        )
        self.assertGreater(result["lambda_home"], 1.80)
        self.assertLess(result["lambda_away"], 1.00)
        self.assertGreater(result["lambda_home"] + result["lambda_away"], 2.70)

    def test_same_league_close_strong_teams_are_not_treated_as_a_mismatch(self):
        data = {
            "teams": {
                "team a": {
                    "name": "Team A", "rating": 1720.0, "team_rating": 1720.0,
                    "league": "la liga", "matches": 180,
                    "last_match_at": "2026-12-12T12:00:00+00:00",
                    "league_last_match_at": "2026-12-12T12:00:00+00:00",
                },
                "team b": {
                    "name": "Team B", "rating": 1650.0, "team_rating": 1650.0,
                    "league": "la liga", "matches": 180,
                    "last_match_at": "2026-12-12T12:00:00+00:00",
                    "league_last_match_at": "2026-12-12T12:00:00+00:00",
                },
            },
            "league_offsets": {},
            "league_pair_cross_games": {},
        }
        result = apply_global_elo_lambda_adjustment(
            1.50, 1.30, "Team A", "Team B", data,
            target_date="2026-12-14T20:00:00+00:00",
            current_league_overrides={"Team A": "la liga", "Team B": "la liga"},
        )
        self.assertEqual(
            result["diagnostics"]["adjustment_method"],
            "global_elo_same_league_goal_difference",
        )
        self.assertGreater(result["lambda_home"], 1.50)
        self.assertLess(result["lambda_away"], 1.30)
        self.assertLess(result["diagnostics"]["total_goals_change"], 0.05)

    def test_unknown_team_does_not_receive_a_fabricated_rating(self):
        result = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Alpha FC", "Untracked Town", self.elo,
        )
        self.assertFalse(result["diagnostics"]["applied"])
        self.assertEqual(result["diagnostics"]["reason"], "team_not_in_historical_database")
        self.assertEqual(result["lambda_home"], 1.50)
        self.assertEqual(result["lambda_away"], 1.20)

    def test_local_team_ratings_remain_active_when_global_elo_cache_is_empty(self):
        local_ratings = {
            "Weak Home FC": {
                "matches_learned": 180,
                "attack_strength": 0.60,
                "defense_weakness": 1.60,
                "league": "premier league",
                "updated_at": "2026-12-18T12:00:00+00:00",
            },
            "Strong Away FC": {
                "matches_learned": 180,
                "attack_strength": 1.60,
                "defense_weakness": 0.60,
                "league": "premier league",
                "updated_at": "2026-12-18T12:00:00+00:00",
            },
        }
        overrides = {
            "Weak Home FC": "premier league",
            "Strong Away FC": "premier league",
        }
        result = apply_global_elo_lambda_adjustment(
            1.45, 1.18,
            "Weak Home FC", "Strong Away FC",
            elo_data={},
            local_ratings=local_ratings,
            target_date="2026-12-19T12:00:00+00:00",
            current_league_overrides=overrides,
            home_advantage_goal_diff=0.27,
        )
        diagnostics = result["diagnostics"]
        self.assertTrue(diagnostics["applied"])
        self.assertEqual(diagnostics["home_elo_record_source"], "dfis_learned_strength_estimate")
        self.assertEqual(diagnostics["away_elo_record_source"], "dfis_learned_strength_estimate")
        self.assertLess(diagnostics["elo_gap"], 0.0)
        self.assertLess(result["lambda_home"], result["lambda_away"])

        # Keep the same home-venue baseline but switch which club owns the
        # stronger learned profile. The predicted favourite must follow that
        # evidence, not remain attached to the home label.
        reversed_result = apply_global_elo_lambda_adjustment(
            1.45, 1.18,
            "Strong Away FC", "Weak Home FC",
            elo_data={},
            local_ratings=local_ratings,
            target_date="2026-12-19T12:00:00+00:00",
            current_league_overrides=overrides,
            home_advantage_goal_diff=0.27,
        )
        self.assertGreater(reversed_result["lambda_home"], result["lambda_home"])
        self.assertLess(reversed_result["lambda_away"], result["lambda_away"])
        self.assertGreater(reversed_result["lambda_home"], reversed_result["lambda_away"])

    def test_neutral_venue_does_not_receive_a_fixed_home_elo_intercept(self):
        local_ratings = {
            "Neutral Home": {
                "matches_learned": 40, "attack_strength": 1.0,
                "defense_weakness": 1.0, "league": "serie a",
                "updated_at": "2026-12-18T12:00:00+00:00",
            },
            "Neutral Away": {
                "matches_learned": 40, "attack_strength": 1.0,
                "defense_weakness": 1.0, "league": "serie a",
                "updated_at": "2026-12-18T12:00:00+00:00",
            },
        }
        result = apply_global_elo_lambda_adjustment(
            1.30, 1.30, "Neutral Home", "Neutral Away",
            elo_data={}, local_ratings=local_ratings,
            target_date="2026-12-19T12:00:00+00:00",
            current_league_overrides={
                "Neutral Home": "serie a", "Neutral Away": "serie a",
            },
            home_advantage_goal_diff=0.0,
        )
        self.assertAlmostEqual(result["lambda_home"], result["lambda_away"], places=8)
        self.assertEqual(result["diagnostics"]["home_advantage_goal_diff_used"], 0.0)
        self.assertEqual(
            result["diagnostics"]["home_advantage_goal_diff_source"],
            "fixture_venue_baseline",
        )

    def test_away_hosted_fixture_uses_negative_home_advantage_baseline(self):
        local_ratings = {
            "Listed Home": {
                "matches_learned": 40, "attack_strength": 1.0,
                "defense_weakness": 1.0, "league": "serie a",
                "updated_at": "2026-12-18T12:00:00+00:00",
            },
            "Actual Host": {
                "matches_learned": 40, "attack_strength": 1.0,
                "defense_weakness": 1.0, "league": "serie a",
                "updated_at": "2026-12-18T12:00:00+00:00",
            },
        }
        result = apply_global_elo_lambda_adjustment(
            1.18, 1.45, "Listed Home", "Actual Host",
            elo_data={}, local_ratings=local_ratings,
            target_date="2026-12-19T12:00:00+00:00",
            current_league_overrides={
                "Listed Home": "serie a", "Actual Host": "serie a",
            },
            home_advantage_goal_diff=-0.27,
        )
        self.assertAlmostEqual(result["lambda_home"], 1.18, places=8)
        self.assertAlmostEqual(result["lambda_away"], 1.45, places=8)
        self.assertEqual(result["diagnostics"]["home_advantage_goal_diff_used"], -0.27)

    def test_missing_global_and_local_ratings_do_not_invent_team_strength(self):
        result = apply_global_elo_lambda_adjustment(
            1.50, 1.20,
            "Unrated Home", "Unrated Away",
            elo_data={},
            local_ratings={},
            target_date="2026-12-19T12:00:00+00:00",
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
        diag = result["diagnostics"]
        self.assertTrue(diag["applied"])
        self.assertEqual(diag["home_elo_record_source"], "global_elo")
        self.assertAlmostEqual(
            diag["home_historical_elo"], self.elo["teams"]["alpha fc"]["rating"], places=1
        )
        self.assertLess(diag["home_elo"], diag["home_historical_elo"])
        self.assertGreater(diag["home_elo"], 1500.0)

    def test_mature_global_elo_outranks_one_match_local_proxy(self):
        data = {
            "teams": {
                "alpha fc": {
                    "name": "Alpha FC", "rating": 1800.0, "team_rating": 1800.0,
                    "league": "la liga", "matches": 100,
                    "last_match_at": "2026-12-14T12:00:00+00:00",
                    "league_last_match_at": "2026-12-14T12:00:00+00:00",
                },
                "beta fc": {
                    "name": "Beta FC", "rating": 1500.0, "team_rating": 1500.0,
                    "league": "la liga", "matches": 100,
                    "last_match_at": "2026-12-14T12:00:00+00:00",
                    "league_last_match_at": "2026-12-14T12:00:00+00:00",
                },
            },
            "league_offsets": {},
            "league_pair_cross_games": {},
        }
        result = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Alpha FC", "Beta FC", data,
            local_ratings={
                "Alpha FC": {
                    "attack_strength": 0.70,
                    "defense_weakness": 1.30,
                    "matches_learned": 1,
                    "updated_at": "2026-12-14T12:00:00+00:00",
                },
            },
            target_date="2026-12-15T20:00:00+00:00",
            current_league_overrides={"Alpha FC": "la liga", "Beta FC": "la liga"},
        )
        diag = result["diagnostics"]
        self.assertEqual(diag["home_elo_record_source"], "global_elo")
        self.assertAlmostEqual(diag["home_historical_elo"], 1800.0, places=1)
        self.assertGreater(diag["home_elo"], diag["away_elo"])
        self.assertGreater(result["lambda_home"], result["lambda_away"])

    def test_2026_27_french_tier_prior_distinguishes_regional_host_from_ligue1(self):
        data = {"teams": {}, "league_offsets": {}, "league_pair_cross_games": {}}
        result = apply_global_elo_lambda_adjustment(
            1.55, 1.10, "Oberlauterbach", "Strasbourg", data,
            target_date="2026-12-18T20:45:00+00:00",
            current_league_overrides={
                "Oberlauterbach": "regional 2",
                "Strasbourg": "ligue 1",
            },
        )
        diag = result["diagnostics"]
        self.assertTrue(diag["same_country_tier_pair"])
        self.assertEqual(diag["home_domestic_tier"], 7)
        self.assertEqual(diag["away_domestic_tier"], 1)
        self.assertEqual(diag["domestic_tier_gap"], 6)
        self.assertLess(result["lambda_home"], 1.55)
        self.assertGreater(result["lambda_away"], 1.10)

    def test_2026_27_national1_and_ligue3_are_adjacent_tiers(self):
        data = {"teams": {}, "league_offsets": {}, "league_pair_cross_games": {}}
        result = apply_global_elo_lambda_adjustment(
            1.45, 1.25, "Nimes", "AS Cannes", data,
            target_date="2026-12-18T18:00:00+00:00",
            current_league_overrides={
                "Nimes": "national 1",
                "AS Cannes": "national",
            },
        )
        diag = result["diagnostics"]
        self.assertTrue(diag["same_country_tier_pair"])
        self.assertEqual(diag["home_domestic_tier"], 4)
        self.assertEqual(diag["away_domestic_tier"], 3)
        self.assertEqual(diag["domestic_tier_gap"], 1)
        self.assertLess(result["lambda_home"], 1.45)
        self.assertGreater(result["lambda_away"], 1.25)

    def test_2026_27_national2_is_the_fifth_tier_not_legacy_fourth_tier(self):
        data = {"teams": {}, "league_offsets": {}, "league_pair_cross_games": {}}
        result = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Pontarlier", "Saint-Étienne", data,
            target_date="2026-12-18T20:00:00+00:00",
            current_league_overrides={
                "Pontarlier": "national 2 2026-27",
                "Saint-Étienne": "ligue 2",
            },
        )
        diag = result["diagnostics"]
        self.assertTrue(diag["same_country_tier_pair"])
        self.assertEqual(diag["home_domestic_tier"], 5)
        self.assertEqual(diag["away_domestic_tier"], 2)
        self.assertEqual(diag["domestic_tier_gap"], 3)
        self.assertLess(result["lambda_home"], 1.50)
        self.assertGreater(result["lambda_away"], 1.20)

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
    def test_existing_rows_are_reused_without_mutation(self):
        existing = [
            make_match("2024-08-01", "Alpha FC", "Beta FC", 1, 0, "Premier League")
        ]
        original = dict(existing[0])

        merged, _ = merge_external_elo_results(
            existing, [], as_of="2024-08-10T00:00:00+00:00",
        )

        self.assertIs(merged[0], existing[0])
        self.assertEqual(existing[0], original)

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

    def test_current_division_override_rebases_using_current_league_offset(self):
        import math
        from datetime import datetime, timezone

        data = self._linked_data()
        data["league_offsets"]["championship"] = -35.0
        data["league_pair_cross_games"]["championship|la liga"] = 8
        data["league_pair_cross_games"]["championship|premier league"] = 5

        home = data["teams"]["alpha fc"]
        away = data["teams"]["gamma fc"]
        home["team_rating"] = 1550.0
        home["rating"] = 1600.0
        home["league"] = "premier league"
        away["team_rating"] = 1580.0
        away["rating"] = 1580.0 + data["league_offsets"].get("la liga", 0.0)
        away["league"] = "la liga"

        result = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Alpha FC", "Gamma FC", data,
            target_date="2024-10-01T00:00:00+00:00",
            current_league_overrides={"Alpha FC": "championship"},
        )
        self.assertTrue(result["diagnostics"]["applied"])
        self.assertTrue(result["diagnostics"]["home_league_rebased"])
        self.assertEqual(result["diagnostics"]["home_current_league"], "championship")
        age_days = (
            datetime(2024, 10, 1, tzinfo=timezone.utc)
            - datetime(2024, 9, 10, 15, 0, tzinfo=timezone.utc)
        ).total_seconds() / 86400.0
        expected_reliability = (21.0 / 33.0) * math.exp(-age_days / 900.0)
        expected_home_elo = 1500.0 + 50.0 * expected_reliability - 35.0
        self.assertAlmostEqual(
            result["diagnostics"]["home_elo_sample_reliability"],
            expected_reliability, places=4,
        )
        self.assertAlmostEqual(result["diagnostics"]["home_elo"], expected_home_elo, places=1)
        self.assertEqual(result["diagnostics"]["transition_bridge_matches"]["home"], 5)
        self.assertAlmostEqual(
            result["lambda_home"] + result["lambda_away"],
            result["diagnostics"]["total_goals_after"], places=6
        )
        self.assertGreater(
            abs(result["diagnostics"]["total_goals_change"]), 1e-6
        )

    def test_current_division_rebase_can_use_an_indirect_historical_bridge(self):
        data = self._linked_data()
        data["league_offsets"]["championship"] = -35.0
        data["league_pair_cross_games"]["championship|la liga"] = 8
        # Championship -> La Liga -> Premier League is an indirect bridge.
        result = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Alpha FC", "Gamma FC", data,
            target_date="2024-10-01T00:00:00+00:00",
            current_league_overrides={"Alpha FC": "championship"},
        )
        self.assertTrue(result["diagnostics"]["applied"])
        self.assertEqual(result["diagnostics"]["transition_bridge_path_support"]["home"], 8)

    def test_stale_historical_division_is_softly_shrunk_not_hard_disabled(self):
        data = self._linked_data()
        data["teams"]["alpha fc"]["league_last_match_at"] = "2023-08-21T00:00:00+00:00"

        stale_result = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Alpha FC", "Gamma FC", data,
            target_date="2024-10-01T00:00:00+00:00",
        )
        fresh_result = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Alpha FC", "Gamma FC", data,
            target_date="2024-10-01T00:00:00+00:00",
            current_league_overrides={"Alpha FC": "premier league"},
        )

        self.assertTrue(stale_result["diagnostics"]["applied"])
        self.assertEqual(
            stale_result["diagnostics"]["home_league_assignment_source"],
            "historical_domestic_proxy",
        )
        self.assertGreater(
            stale_result["diagnostics"]["home_league_assignment_confidence"], 0.0
        )
        self.assertLess(
            stale_result["diagnostics"]["home_league_assignment_confidence"], 1.0
        )
        self.assertGreater(
            abs(fresh_result["diagnostics"]["lambda_log_shift"]),
            abs(stale_result["diagnostics"]["lambda_log_shift"]),
        )
        self.assertAlmostEqual(
            stale_result["lambda_home"] + stale_result["lambda_away"],
            stale_result["diagnostics"]["total_goals_after"], places=6
        )
        self.assertGreater(
            abs(stale_result["diagnostics"]["total_goals_change"]), 1e-6
        )

    def test_cup_match_does_not_refresh_missing_domestic_assignment(self):
        data = self._linked_data()
        # The team has a recent cup appearance in last_match_at, but no dated
        # domestic evidence. That must not be used to claim its current league.
        data["teams"]["alpha fc"]["league_last_match_at"] = None
        data["teams"]["alpha fc"]["last_match_at"] = "2024-09-10T00:00:00+00:00"
        result = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Alpha FC", "Gamma FC", data,
            target_date="2024-10-01T00:00:00+00:00",
        )
        self.assertFalse(result["diagnostics"]["applied"])
        self.assertEqual(
            result["diagnostics"]["reason"],
            "current_league_assignment_unreliable",
        )
        self.assertEqual(result["lambda_home"], 1.50)
        self.assertEqual(result["lambda_away"], 1.20)

    def test_stale_same_league_assignment_is_softly_shrunk(self):
        data = self._linked_data()
        data["teams"]["alpha fc"]["league_last_match_at"] = "2024-01-01T00:00:00+00:00"
        data["teams"]["beta fc"]["league_last_match_at"] = "2024-08-12T00:00:00+00:00"
        result = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Alpha FC", "Beta FC", data,
            target_date="2024-10-01T00:00:00+00:00",
        )
        self.assertTrue(result["diagnostics"]["applied"])
        self.assertLess(
            result["diagnostics"]["home_league_assignment_confidence"], 1.0
        )

    def test_team_record_lookup_resolves_aliases_and_ignores_internal_metadata(self):
        records = {
            "Barcelona FC": {"matches_learned": 12, "attack_strength": 1.2},
            "_global_elo": {"teams": {}, "aliases": {"barca": "barcelona fc"}},
            "_feature_profiles": {"barca": {"matches": 99}},
        }
        lookup = build_team_record_lookup(
            records,
            aliases={"barca": "barcelona fc"},
        )
        self.assertIs(
            lookup["barca"],
            records["Barcelona FC"],
        )
        self.assertNotIn("_global_elo", lookup)
        self.assertNotIn("_feature_profiles", lookup)



class EuropeanTierCoverageTests(unittest.TestCase):
    def test_untracked_clubs_receive_same_country_tier_prior_across_supported_pyramids(self):
        cases = (
            ("Real Ávila", "Real Madrid", "segunda federacion", "la liga", 3),
            ("National League North Club", "Premier League Club", "national league north", "premier league", 5),
            ("Serie D Club", "Serie A Club", "serie d", "serie a", 3),
            ("Oberliga Club", "Bundesliga Club", "oberliga", "bundesliga", 4),
            ("National 3 Club", "Ligue 1 Club", "national 3", "ligue 1", 4),
            ("Tweede Divisie Club", "Eredivisie Club", "tweede divisie", "eredivisie", 2),
            ("Liga 3 Club", "Primeira Liga Club", "liga 3", "primeira liga", 2),
            ("Scottish League Two Club", "Scottish Premiership Club", "scottish league two", "scottish premiership", 3),
            ("Challenger Pro League Club", "Pro League Club", "challenger pro league", "pro league", 1),
            ("TFF 3 Lig Club", "Super Lig Club", "tff 3 lig", "super lig", 3),
        )
        for lower_name, top_name, lower_league, top_league, expected_gap in cases:
            with self.subTest(lower_league=lower_league):
                result = apply_global_elo_lambda_adjustment(
                    1.50, 1.20, lower_name, top_name,
                    {"teams": {}, "league_offsets": {}, "league_pair_cross_games": {}},
                    target_date="2026-12-15T20:00:00+00:00",
                    current_league_overrides={
                        lower_name: lower_league,
                        top_name: top_league,
                    },
                )
                diag = result["diagnostics"]
                self.assertTrue(diag["applied"], diag)
                self.assertTrue(diag["same_country_tier_pair"], diag)
                self.assertEqual(diag["domestic_tier_gap"], expected_gap)
                self.assertLess(result["lambda_home"], 1.50)
                self.assertGreater(result["lambda_away"], 1.20)

if __name__ == "__main__":
    unittest.main()


class HistoryEloSourceTests(unittest.TestCase):
    def test_blank_competition_type_recognizes_non_english_domestic_league_labels(self):
        data = build_global_elo_ratings([
            make_match(
                "2026-12-10", "Local A", "Local B", 2, 0,
                "La Liga", competition_type="",
            )
        ])
        self.assertEqual(data["teams"]["local a"]["league"], "la liga")
        self.assertIsNotNone(data["teams"]["local a"]["league_last_match_at"])

    def test_normalizes_finished_domestic_results_and_cup_type(self):
        rows = normalize_history_elo_results([
            {
                "match_id": "espn_6_0",
                "match_date": "2026-12-12T17:30:00+00:00",
                "league": "La Liga",
                "home_team": "Málaga",
                "away_team": "Barcelona",
                "home_score": 0,
                "away_score": 6,
                "status": "FINISHED",
            },
            {
                "match_id": "scheduled",
                "match_date": "2026-12-15T20:00:00+00:00",
                "league": "国王杯",
                "home_team": "Real Zaragoza",
                "away_team": "Barcelona",
                "home_score": 0,
                "away_score": 0,
                "status": "SCHEDULED",
            },
            {
                "match_id": "cup",
                "match_date": "2026-12-10T20:00:00+00:00",
                "league": "Champions League",
                "home_team": "Barcelona",
                "away_team": "Manchester City",
                "home_score": 2,
                "away_score": 1,
                "status": "FINISHED",
            },
        ])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["home_team"], "Málaga")
        self.assertEqual(rows[0]["away_score"], 6)
        self.assertEqual(rows[0]["competition_type"], "league")
        self.assertEqual(rows[0]["season"], "2026-27")
        self.assertEqual(rows[1]["competition_type"], "cup")

    def test_ignores_finished_rows_without_valid_scores_or_teams(self):
        rows = normalize_history_elo_results([
            {
                "match_date": "2026-12-12T17:30:00+00:00",
                "league": "La Liga",
                "home_team": "Barcelona",
                "away_team": "Málaga",
                "home_score": None,
                "away_score": 0,
                "status": "FINISHED",
            },
            {
                "match_date": "2026-12-12T17:30:00+00:00",
                "league": "La Liga",
                "home_team": "Barcelona",
                "away_team": "Barcelona",
                "home_score": 1,
                "away_score": 0,
                "status": "FINISHED",
            },
        ])
        self.assertEqual(rows, [])


class CrossTierCupGoalDifferenceTests(unittest.TestCase):
    def test_old_division_bridge_cannot_replace_current_tier_pair_prior(self):
        # Production-shaped regression: Rayo's historical Elo record still
        # says Segunda División, but its verified 2026/27 roster assignment is
        # Primera Federación. Eight old Segunda División/La Liga bridge games
        # must not be mistaken for eight current Primera Federación/La Liga
        # bridge games.
        data = {
            "teams": {
                "rayo majadahonda": {
                    "name": "Rayo Majadahonda",
                    "rating": 1430.3,
                    "team_rating": 1430.3,
                    "league": "segunda division",
                    "matches": 47,
                    "last_match_at": "2026-12-12T12:00:00+00:00",
                    "league_last_match_at": "2025-11-02T12:00:00+00:00",
                },
                "osasuna": {
                    "name": "Osasuna",
                    "rating": 1516.3,
                    "team_rating": 1516.3,
                    "league": "la liga",
                    "matches": 120,
                    "last_match_at": "2026-12-12T12:00:00+00:00",
                    "league_last_match_at": "2026-12-12T12:00:00+00:00",
                },
            },
            "league_offsets": {
                "primera federacion": 65.0,
                "la liga": -65.0,
            },
            "league_cross_games": {
                "primera federacion": 30,
                "la liga": 30,
            },
            "league_pair_cross_games": {
                "la liga|segunda division": 8,
                "primera federacion|segunda division": 12,
                "la liga|tercera federacion": 20,
            },
        }
        result = apply_global_elo_lambda_adjustment(
            1.45434, 1.14984, "Rayo Majadahonda", "Osasuna", data,
            target_date="2026-12-15T20:00:00+00:00",
            current_league_overrides={
                "Rayo Majadahonda": "primera federacion",
                "Osasuna": "la liga",
            },
        )
        diag = result["diagnostics"]
        self.assertTrue(diag["applied"], diag)
        self.assertTrue(diag["same_country_tier_pair"], diag)
        self.assertTrue(diag["historical_cross_league_pair"], diag)
        self.assertEqual(diag["historical_league_pair_cross_games"], 8)
        self.assertEqual(diag["home_current_league"], "primera federacion")
        self.assertEqual(diag["away_current_league"], "la liga")
        self.assertEqual(diag["domestic_tier_gap"], 2)
        self.assertEqual(diag["tier_gap_bridge_confidence"], 0.0)
        self.assertEqual(diag["tier_gap_rating_adjustment"], -180.0)
        self.assertEqual(
            diag["cross_league_confidence_source"],
            "same_country_tier_hierarchy",
        )
        self.assertLess(result["lambda_home"], 1.45434)
        self.assertGreater(result["lambda_away"], 1.14984)

    def test_untracked_second_federation_club_uses_verified_tier_prior(self):
        # Real Ávila has no reliable individual global-Elo sample in the
        # current archive. Its verified current division must still prevent
        # the model from treating it as a top-flight-equivalent neutral club.
        data = {
            "teams": {
                "real madrid": {
                    "name": "Real Madrid",
                    "rating": 1769.2,
                    "team_rating": 1769.2,
                    "league": "la liga",
                    "matches": 139,
                    "last_match_at": "2026-12-14T01:55:36+00:00",
                    "league_last_match_at": "2026-12-14T01:55:36+00:00",
                },
            },
            "league_offsets": {},
            "league_pair_cross_games": {},
        }
        result = apply_global_elo_lambda_adjustment(
            1.405, 1.224, "Real Ávila", "Real Madrid", data,
            target_date="2026-12-17T20:00:00+00:00",
            current_league_overrides={
                "Real Ávila": "segunda federacion",
                "Real Madrid": "la liga",
            },
        )
        diag = result["diagnostics"]
        self.assertTrue(diag["applied"])
        self.assertEqual(diag["home_elo_record_source"], "neutral_competition_prior")
        self.assertEqual(diag["home_current_league"], "segunda federacion")
        self.assertEqual(diag["away_current_league"], "la liga")
        self.assertTrue(diag["same_country_tier_pair"])
        self.assertEqual(diag["domestic_tier_gap"], 3)
        self.assertEqual(
            diag["adjustment_method"],
            "global_elo_tier_goal_difference",
        )
        self.assertLess(result["lambda_home"], 1.405)
        self.assertGreater(result["lambda_away"], 1.224)
        self.assertLessEqual(diag["cup_goal_diff_blend_weight"], 0.86)

    def test_fresh_spanish_tier_assignments_use_empirical_cup_goal_difference(self):
        data = {
            "teams": {
                "real zaragoza": {
                    "name": "Real Zaragoza",
                    "rating": 1433.6,
                    "team_rating": 1433.6,
                    "league": "segunda division",
                    "matches": 524,
                    "last_match_at": "2025-11-02T12:00:00+00:00",
                    "league_last_match_at": "2025-11-02T12:00:00+00:00",
                },
                "barcelona": {
                    "name": "Barcelona",
                    "rating": 1773.4,
                    "team_rating": 1773.4,
                    "league": "la liga",
                    "matches": 124,
                    "last_match_at": "2026-12-12T12:00:00+00:00",
                    "league_last_match_at": "2026-12-12T12:00:00+00:00",
                },
            },
            "league_offsets": {},
            "league_pair_cross_games": {},
        }
        result = apply_global_elo_lambda_adjustment(
            1.406, 1.349, "Real Zaragoza", "Barcelona", data,
            target_date="2026-12-15T20:00:00+00:00",
            current_league_overrides={
                "Real Zaragoza": "primera federacion",
                "Barcelona": "la liga",
            },
        )

        diag = result["diagnostics"]
        self.assertTrue(diag["applied"])
        self.assertEqual(
            diag["adjustment_method"],
            "global_elo_tier_goal_difference",
        )
        self.assertTrue(diag["same_country_tier_pair"])
        self.assertGreater(diag["home_elo"], diag["home_historical_elo"])
        self.assertEqual(diag["home_domestic_tier"], 3)
        self.assertEqual(result["diagnostics"]["away_domestic_tier"], 1)
        self.assertEqual(result["diagnostics"]["domestic_tier_gap"], 2)
        self.assertEqual(
            result["diagnostics"]["cross_league_confidence_source"],
            "same_country_tier_hierarchy",
        )
        # This fixture has a verified tier hierarchy but no actual cross-tier
        # cup bridge, so the structural prior stays moderate rather than
        # dictating the match outcome.
        self.assertGreater(result["diagnostics"]["cup_goal_diff_blend_weight"], 0.0)
        self.assertLessEqual(result["diagnostics"]["cup_goal_diff_blend_weight"], 0.86)
        self.assertLess(result["lambda_home"], 0.82)
        self.assertGreater(result["lambda_away"], 2.20)
        self.assertGreater(
            result["lambda_home"] + result["lambda_away"], 2.755
        )
        self.assertGreater(result["diagnostics"]["total_goals_change"], 0.0)
        self.assertLess(
            result["diagnostics"]["target_goal_difference"], -1.50
        )

    def test_tier_prior_is_discounted_when_local_ratings_already_cover_history(self):
        data = {
            "teams": {
                "real zaragoza": {
                    "name": "Real Zaragoza", "rating": 1433.6,
                    "team_rating": 1433.6, "league": "segunda division",
                    "matches": 524,
                    "last_match_at": "2025-11-02T12:00:00+00:00",
                    "league_last_match_at": "2025-11-02T12:00:00+00:00",
                },
                "barcelona": {
                    "name": "Barcelona", "rating": 1773.4,
                    "team_rating": 1773.4, "league": "la liga",
                    "matches": 124,
                    "last_match_at": "2026-12-12T12:00:00+00:00",
                    "league_last_match_at": "2026-12-12T12:00:00+00:00",
                },
            },
            "league_offsets": {},
            "league_pair_cross_games": {},
        }
        kwargs = {
            "lambda_home": 1.406,
            "lambda_away": 1.349,
            "home_team": "Real Zaragoza",
            "away_team": "Barcelona",
            "elo_data": data,
            "target_date": "2026-12-15T20:00:00+00:00",
            "current_league_overrides": {
                "Real Zaragoza": "primera federacion",
                "Barcelona": "la liga",
            },
        }
        independent = apply_global_elo_lambda_adjustment(**kwargs)
        overlap_aware = apply_global_elo_lambda_adjustment(
            **kwargs,
            local_ratings={
                "Real Zaragoza": {"matches_learned": 100},
                "Barcelona": {"matches_learned": 100},
            },
        )
        self.assertLess(
            overlap_aware["diagnostics"]["tier_local_overlap_discount"], 1.0
        )
        self.assertLess(
            overlap_aware["diagnostics"]["club_strength_blend_weight"],
            independent["diagnostics"]["club_strength_blend_weight"],
        )
        self.assertGreater(
            overlap_aware["diagnostics"]["club_strength_blend_weight"], 0.20
        )
        self.assertLessEqual(
            independent["diagnostics"]["club_strength_blend_weight"], 0.86
        )
        # The correction is reduced, not removed: the known stronger club still
        # receives the higher expected-goals share.
        self.assertLess(overlap_aware["lambda_home"], kwargs["lambda_home"])
        self.assertGreater(overlap_aware["lambda_away"], kwargs["lambda_away"])

    def test_historical_cross_league_bridge_uses_club_elo_when_current_division_is_missing(self):
        data = {
            "teams": {
                "real zaragoza": {
                    "name": "Real Zaragoza",
                    "rating": 1433.6,
                    "team_rating": 1433.6,
                    "league": "segunda division",
                    "matches": 524,
                    "last_match_at": "2025-11-02T12:00:00+00:00",
                    "league_last_match_at": "2025-11-02T12:00:00+00:00",
                },
                "barcelona": {
                    "name": "Barcelona",
                    "rating": 1773.4,
                    "team_rating": 1773.4,
                    "league": "la liga",
                    "matches": 124,
                    "last_match_at": "2026-12-12T12:00:00+00:00",
                    "league_last_match_at": "2026-12-12T12:00:00+00:00",
                },
            },
            "league_offsets": {},
            "league_pair_cross_games": {"la liga|segunda division": 8},
        }
        result = apply_global_elo_lambda_adjustment(
            1.4915, 1.1785, "Real Zaragoza", "Barcelona", data,
            target_date="2026-12-15T20:00:00+00:00",
            current_league_overrides={"Barcelona": "la liga"},
                    )

        diag = result["diagnostics"]
        self.assertTrue(diag["applied"])
        self.assertEqual(
            diag["adjustment_method"],
            "global_elo_cross_league_goal_difference_direct_bridge",
        )
        self.assertTrue(diag["historical_cross_league_pair"])
        self.assertFalse(diag["same_country_tier_pair"])
        self.assertEqual(diag["historical_league_pair_cross_games"], 8)
        self.assertEqual(
            diag["club_strength_prior_source"],
            "historical_cross_league_bridge",
        )
        # The same long-term club-strength prior applies regardless of whether
        # the target fixture is a cup or a league match. It must move the
        # favourite's scoring mean up, reduce the underdog's, and may increase
        # the total expected-goals budget for a large mismatch.
        self.assertLess(result["lambda_home"], 0.82)
        self.assertEqual(diag["home_elo_record_source"], "global_elo")
        self.assertGreater(diag["home_elo"], diag["home_historical_elo"])
        # The old Zaragoza Elo is more than a year stale. Its deviation from
        # baseline is therefore shrunk before the cross-league bridge is used.
        # No hard-coded 3.0 goal floor: the favourite's expected goals
        # follow the continuous Elo/bridge calibration for this strength gap.
        self.assertGreater(result["lambda_away"], 2.20)
        self.assertLess(result["lambda_away"], 2.80)
        self.assertNotIn("high_mismatch_favorite_lambda_floor", diag)
        self.assertNotIn("club_strength_floor_applied", diag)
        self.assertGreater(
            result["lambda_home"] + result["lambda_away"], 2.67
        )
        self.assertLess(diag["target_goal_difference"], -1.50)
        self.assertGreater(diag["total_goals_change"], 0.0)

    def test_historical_bridge_prior_is_competition_independent(self):
        data = {
            "teams": {
                "real zaragoza": {
                    "name": "Real Zaragoza", "rating": 1433.6, "team_rating": 1433.6,
                    "league": "segunda division", "matches": 524,
                    "last_match_at": "2025-11-02T12:00:00+00:00",
                    "league_last_match_at": "2025-11-02T12:00:00+00:00",
                },
                "barcelona": {
                    "name": "Barcelona", "rating": 1773.4, "team_rating": 1773.4,
                    "league": "la liga", "matches": 124,
                    "last_match_at": "2026-12-12T12:00:00+00:00",
                    "league_last_match_at": "2026-12-12T12:00:00+00:00",
                },
            },
            "league_offsets": {},
            "league_pair_cross_games": {"la liga|segunda division": 8},
        }
        result = apply_global_elo_lambda_adjustment(
            1.4915, 1.1785, "Real Zaragoza", "Barcelona", data,
            target_date="2026-12-15T20:00:00+00:00",
            current_league_overrides={"Barcelona": "la liga"},
                    )
        self.assertEqual(
            result["diagnostics"]["adjustment_method"],
            "global_elo_cross_league_goal_difference_direct_bridge",
        )
        self.assertTrue(result["diagnostics"]["historical_cross_league_pair"])
        self.assertEqual(
            result["diagnostics"]["club_strength_prior_source"],
            "historical_cross_league_bridge",
        )

    def test_one_current_assignment_and_recent_opponent_history_enable_tier_proxy(self):
        data = {
            "teams": {
                "real zaragoza": {
                    "name": "Real Zaragoza",
                    "rating": 1433.6,
                    "team_rating": 1433.6,
                    "league": "segunda division",
                    "matches": 524,
                    "last_match_at": "2025-11-02T12:00:00+00:00",
                    "league_last_match_at": "2025-11-02T12:00:00+00:00",
                },
                "barcelona": {
                    "name": "Barcelona",
                    "rating": 1773.4,
                    "team_rating": 1773.4,
                    "league": "la liga",
                    "matches": 124,
                    "last_match_at": "2026-12-12T12:00:00+00:00",
                    "league_last_match_at": "2026-12-12T12:00:00+00:00",
                },
            },
            "league_offsets": {},
            "league_pair_cross_games": {},
        }
        result = apply_global_elo_lambda_adjustment(
            1.406, 1.349, "Real Zaragoza", "Barcelona", data,
            target_date="2026-12-15T20:00:00+00:00",
            current_league_overrides={"Real Zaragoza": "primera federacion"},
        )

        diag = result["diagnostics"]
        self.assertTrue(diag["applied"])
        self.assertTrue(diag["same_country_tier_proxy_pair"])
        self.assertEqual(diag["club_strength_prior_source"], "dated_domestic_tier_proxy")
        self.assertAlmostEqual(diag["tier_proxy_confidence"], 1.0, places=2)
        self.assertEqual(diag["home_domestic_tier"], 3)
        self.assertEqual(diag["away_domestic_tier"], 1)
        self.assertLess(result["lambda_home"], 1.406)
        self.assertGreater(result["lambda_away"], 1.349)

    def test_recent_historical_domestic_records_need_no_per_team_registry(self):
        data = {
            "teams": {
                "real avila": {
                    "name": "Real Ávila",
                    "rating": 1510.0, "team_rating": 1510.0,
                    "league": "Segunda Federación", "matches": 35,
                    "last_match_at": "2026-12-10T12:00:00+00:00",
                    "league_last_match_at": "2026-12-10T12:00:00+00:00",
                },
                "real madrid": {
                    "name": "Real Madrid",
                    "rating": 1710.0, "team_rating": 1710.0,
                    "league": "La Liga", "matches": 180,
                    "last_match_at": "2026-12-12T12:00:00+00:00",
                    "league_last_match_at": "2026-12-12T12:00:00+00:00",
                },
            },
            "league_offsets": {},
            "league_pair_cross_games": {},
        }
        result = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Real Ávila", "Real Madrid", data,
            target_date="2026-12-15T20:00:00+00:00",
        )

        diag = result["diagnostics"]
        self.assertTrue(diag["applied"])
        self.assertTrue(diag["same_country_tier_proxy_pair"])
        self.assertEqual(diag["club_strength_prior_source"], "dated_domestic_tier_proxy")
        self.assertEqual(diag["domestic_tier_gap"], 3)
        self.assertLess(result["lambda_home"], 1.50)
        self.assertGreater(result["lambda_away"], 1.20)

    def test_old_domestic_tier_proxy_is_not_treated_as_current(self):
        data = {
            "teams": {
                "old lower tier": {
                    "name": "Old Lower Tier",
                    "rating": 1500.0, "team_rating": 1500.0,
                    "league": "Segunda Federación", "matches": 80,
                    "last_match_at": "2025-03-01T12:00:00+00:00",
                    "league_last_match_at": "2025-03-01T12:00:00+00:00",
                },
                "top tier": {
                    "name": "Top Tier",
                    "rating": 1500.0, "team_rating": 1500.0,
                    "league": "La Liga", "matches": 80,
                    "last_match_at": "2026-12-12T12:00:00+00:00",
                    "league_last_match_at": "2026-12-12T12:00:00+00:00",
                },
            },
            "league_offsets": {},
            "league_pair_cross_games": {},
        }
        result = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Old Lower Tier", "Top Tier", data,
            target_date="2026-12-15T20:00:00+00:00",
        )
        self.assertFalse(result["diagnostics"]["applied"])
        self.assertFalse(result["diagnostics"].get("same_country_tier_proxy_pair", False))
        self.assertEqual(result["diagnostics"]["reason"], "cross_league_network_disconnected")




class LowSampleCurrentTierPriorTests(unittest.TestCase):
    def test_current_tier_overrides_rescue_missing_historical_league_and_small_samples(self):
        data = {
            "teams": {
                "lower tier club": {
                    "name": "Lower Tier Club", "rating": 1500.0,
                    "team_rating": 1500.0, "league": "",
                    "matches": 3,
                    "last_match_at": "2026-12-10T12:00:00+00:00",
                    "league_last_match_at": None,
                },
                "top tier club": {
                    "name": "Top Tier Club", "rating": 1510.0,
                    "team_rating": 1510.0, "league": "la liga",
                    "matches": 120,
                    "last_match_at": "2026-12-12T12:00:00+00:00",
                    "league_last_match_at": "2026-12-12T12:00:00+00:00",
                },
            },
            "league_offsets": {},
            "league_pair_cross_games": {},
        }
        result = apply_global_elo_lambda_adjustment(
            1.58, 1.17, "Lower Tier Club", "Top Tier Club", data,
            target_date="2026-12-14T20:00:00+00:00",
            current_league_overrides={
                "Lower Tier Club": "primera federacion",
                "Top Tier Club": "la liga",
            },
        )
        diag = result["diagnostics"]
        self.assertTrue(diag["applied"])
        self.assertEqual(diag["adjustment_method"], "global_elo_tier_goal_difference")
        self.assertEqual(diag["home_historical_league_source"], "current_domestic_override")
        self.assertEqual(diag["domestic_tier_gap"], 2)
        self.assertLess(diag["tier_gap_rating_adjustment"], 0.0)
        self.assertLess(result["lambda_home"], 1.58)
        self.assertGreater(result["lambda_away"], 1.17)

    def test_current_tier_pair_can_use_neutral_elo_records_when_club_is_untracked(self):
        data = {
            "teams": {},
            "league_offsets": {},
            "league_pair_cross_games": {},
        }
        result = apply_global_elo_lambda_adjustment(
            1.58, 1.17, "Lower Tier Club", "Top Tier Club", data,
            target_date="2026-12-14T20:00:00+00:00",
            current_league_overrides={
                "Lower Tier Club": "primera federacion",
                "Top Tier Club": "la liga",
            },
        )
        self.assertTrue(result["diagnostics"]["applied"])
        self.assertEqual(result["diagnostics"]["home_elo_record_source"], "neutral_competition_prior")
        self.assertLess(result["lambda_home"], 1.58)
        self.assertGreater(result["lambda_away"], 1.17)

    def test_tier_prior_reconciles_with_observed_league_offsets(self):
        data = {
            "teams": {
                "lower tier club": {
                    "name": "Lower Tier Club", "rating": 1480.0,
                    "team_rating": 1500.0, "league": "Primera Federacion",
                    "matches": 40,
                    "last_match_at": "2026-12-13T12:00:00+00:00",
                    "league_last_match_at": "2026-12-13T12:00:00+00:00",
                },
                "top tier club": {
                    "name": "Top Tier Club", "rating": 1540.0,
                    "team_rating": 1500.0, "league": "La Liga",
                    "matches": 40,
                    "last_match_at": "2026-12-13T12:00:00+00:00",
                    "league_last_match_at": "2026-12-13T12:00:00+00:00",
                },
            },
            "league_offsets": {
                "primera federacion": -20.0,
                "la liga": 40.0,
            },
            "league_cross_games": {
                "primera federacion": 4,
                "la liga": 4,
            },
            "league_pair_cross_games": {
                "la liga|primera federacion": 4,
            },
        }
        result = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "Lower Tier Club", "Top Tier Club", data,
            target_date="2026-12-14T20:00:00+00:00",
            current_league_overrides={
                "Lower Tier Club": "Primera Federacion",
                "Top Tier Club": "La Liga",
            },
        )

        diag = result["diagnostics"]
        # The raw Elo gap already contains the observed -60 league-offset
        # difference. With four supporting cup results, blend that observation
        # halfway with the -180 structural prior for this two-tier gap.
        self.assertEqual(diag["tier_gap_league_offset_support"], 4)
        self.assertEqual(diag["tier_gap_bridge_confidence"], 0.5)
        self.assertEqual(diag["tier_gap_observed_league_offset_gap"], -60.0)
        self.assertEqual(diag["tier_gap_structural_rating_prior"], -180.0)
        self.assertEqual(diag["tier_gap_rating_adjustment"], -60.0)
        self.assertEqual(diag["effective_elo_gap_for_prior"], -120.0)

    def test_strong_lower_tier_match_evidence_is_not_overruled_by_tier_prior(self):
        data = {
            "teams": {},
            "league_offsets": {},
            "league_pair_cross_games": {},
        }
        # The lower-tier side's strong XI/recent form is already reflected in
        # its pre-Elo lambda. Tier is context, not a rule that it must lose.
        result = apply_global_elo_lambda_adjustment(
            2.20, 0.80, "Lower Tier Club", "Top Tier Club", data,
            target_date="2026-12-14T20:00:00+00:00",
            current_league_overrides={
                "Lower Tier Club": "primera federacion",
                "Top Tier Club": "la liga",
            },
            base_goal_diff_confidence=1.0,
        )

        diag = result["diagnostics"]
        self.assertTrue(diag["current_evidence_opposes_tier_prior"])
        self.assertLess(diag["tier_prior_conflict_discount"], 1.0)
        self.assertLess(diag["club_strength_blend_weight"], 0.25)
        # The structural tier prior must not erase the already evidence-backed
        # advantage of the lower-tier side.
        self.assertGreater(result["lambda_home"], result["lambda_away"])

    def test_elo_strength_factor_is_reliability_shrunk_and_time_safe(self):
        strong = {
            "rating": 1800.0, "matches": 120,
            "last_match_at": "2026-12-12T12:00:00+00:00",
        }
        factor, confidence = team_strength_factor_from_elo(
            strong, "2026-12-14T20:00:00+00:00"
        )
        self.assertGreater(factor, 1.0)
        self.assertGreater(confidence, 0.0)
        future_factor, future_confidence = team_strength_factor_from_elo(
            strong, "2026-12-11T20:00:00+00:00"
        )
        self.assertEqual(future_factor, 1.0)
        self.assertEqual(future_confidence, 0.0)


class ConnectedCompetitionNetworkTests(unittest.TestCase):
    def test_league_bridges_are_transitive_not_direct_pair_only(self):
        pair_counts = {
            "league a|league b": 12,
            "league b|league c": 9,
        }
        self.assertEqual(
            _widest_league_bridge_support("league a", "league c", pair_counts), 9
        )
        self.assertEqual(
            _widest_league_bridge_support("league a", "league d", pair_counts), 0
        )

    def test_cross_league_prior_uses_indirect_bridge_path(self):
        data = {
            "teams": {
                "club a": {
                    "name": "Club A", "rating": 1580.0, "team_rating": 1550.0,
                    "league": "league a", "matches": 60,
                    "last_match_at": "2026-12-10T12:00:00+00:00",
                    "league_last_match_at": "2026-12-10T12:00:00+00:00",
                },
                "club c": {
                    "name": "Club C", "rating": 1450.0, "team_rating": 1500.0,
                    "league": "league c", "matches": 60,
                    "last_match_at": "2026-12-10T12:00:00+00:00",
                    "league_last_match_at": "2026-12-10T12:00:00+00:00",
                },
            },
            "league_offsets": {"league a": 30.0, "league c": -50.0},
            "league_pair_cross_games": {
                "league a|league b": 12,
                "league b|league c": 9,
            },
            "league_bridge_support": {"league a|league c": 9},
        }
        result = apply_global_elo_lambda_adjustment(
            1.45, 1.25, "Club A", "Club C", data,
            target_date="2026-12-14T20:00:00+00:00",
        )
        self.assertTrue(result["diagnostics"]["applied"])
        self.assertEqual(result["diagnostics"]["league_pair_cross_games"], 0)
        self.assertEqual(result["diagnostics"]["league_bridge_support"], 9)
        self.assertEqual(
            result["diagnostics"]["club_strength_prior_source"],
            "historical_cross_league_bridge",
        )
        # Club A is 130 Elo points stronger, so its expected-goal mean rises.
        self.assertGreater(result["lambda_home"], 1.45)
        self.assertLess(result["lambda_away"], 1.25)

    def test_match_network_allows_comparison_without_league_labels(self):
        rows = [
            make_match(
                f"2024-08-{i + 1:02d}", "Network Strong", "Network Weak",
                3, 0, "Unknown Competition", competition_type="cup",
            )
            for i in range(10)
        ]
        data = build_global_elo_ratings(rows)
        self.assertEqual(
            data["team_network"]["network strong"]["component_id"],
            data["team_network"]["network weak"]["component_id"],
        )
        result = apply_global_elo_lambda_adjustment(
            1.40, 1.20, "Network Strong", "Network Weak", data,
            target_date="2026-12-14T20:00:00+00:00",
        )
        self.assertTrue(result["diagnostics"]["network_connected"])
        self.assertTrue(result["diagnostics"]["applied"])
        self.assertTrue(result["diagnostics"]["connected_network_strength_prior"])

    def test_low_sample_ratings_are_shrunk_not_blocked(self):
        data = build_global_elo_ratings([
            make_match("2026-12-10", "Small Sample A", "Small Sample B", 2, 0, "Premier League")
        ])
        result = apply_global_elo_lambda_adjustment(
            1.40, 1.20, "Small Sample A", "Small Sample B", data,
            target_date="2026-12-14T20:00:00+00:00",
        )
        self.assertTrue(result["diagnostics"]["applied"])
        self.assertLess(result["diagnostics"]["home_reliability"], 0.20)
        self.assertGreater(result["diagnostics"]["club_strength_blend_weight"], 0.0)



class ExpandedDomesticTierTests(unittest.TestCase):
    def test_spanish_rfeF_lower_divisions_and_group_labels_are_recognized(self):
        from global_elo import _league_tier_info

        self.assertEqual(_league_tier_info("Segunda Federación"), ("esp", 4))
        self.assertEqual(_league_tier_info("Segunda Federación - Group 3"), ("esp", 4))
        self.assertEqual(_league_tier_info("Segunda RFEF Grupo 3"), ("esp", 4))
        self.assertEqual(_league_tier_info("Tercera Federación - Grupo 5"), ("esp", 5))
        self.assertEqual(_league_tier_info("Tercera RFEF"), ("esp", 5))

    def test_common_lower_tiers_in_other_supported_pyramids_are_recognized(self):
        from global_elo import _league_tier_info

        self.assertEqual(_league_tier_info("Serie D Girone B"), ("ita", 4))
        self.assertEqual(_league_tier_info("Regionalliga West"), ("ger", 4))
        self.assertEqual(_league_tier_info("National 2"), ("fra", 4))
        self.assertEqual(_league_tier_info("National League North"), ("eng", 6))

    def test_spanish_fourth_tier_vs_second_tier_moves_lambda_toward_malaga(self):
        data = {
            "teams": {
                "ce europa": {
                    "name": "CE Europa", "rating": 1500.0, "team_rating": 1500.0,
                    "league": "Segunda Federación", "matches": 30,
                    "last_match_at": "2026-12-13T12:00:00+00:00",
                    "league_last_match_at": "2026-12-13T12:00:00+00:00",
                },
                "malaga": {
                    "name": "Malaga", "rating": 1500.0, "team_rating": 1500.0,
                    "league": "Segunda Division", "matches": 30,
                    "last_match_at": "2026-12-13T12:00:00+00:00",
                    "league_last_match_at": "2026-12-13T12:00:00+00:00",
                },
            },
            "league_offsets": {},
            "league_pair_cross_games": {},
        }
        result = apply_global_elo_lambda_adjustment(
            1.50, 1.20, "CE Europa", "Malaga", data,
            target_date="2026-12-14T20:00:00+00:00",
            current_league_overrides={
                "CE Europa": "Segunda Federación - Group 3",
                "Malaga": "Segunda División",
            },
        )

        diag = result["diagnostics"]
        self.assertTrue(diag["same_country_tier_pair"])
        self.assertEqual(diag["domestic_tier_gap"], 2)
        self.assertEqual(diag["tier_gap_rating_adjustment"], -180.0)
        self.assertLess(result["lambda_home"], 1.50)
        self.assertGreater(result["lambda_away"], 1.20)
