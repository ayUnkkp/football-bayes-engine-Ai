import unittest

from live_update_scheduler import (
    select_automatic_live_update,
    select_unseen_event_batch,
    events_from_snapshots,
    unreported_events_from_snapshots,
    reported_event_identity_keys,
    event_identity_key,
    reconcile_score_from_events,
    reconcile_clock_from_events,
    synthesize_yellow_card_events,
    is_halftime_status,
)


class AutomaticLiveUpdateTests(unittest.TestCase):
    def select(self, **overrides):
        args = {
            "norm_status": "IN_PLAY",
            "halftime_completed": False,
            "new_event_reason": None,
            "score_changed": False,
            "kickoff_tick": False,
            "second_half_restart_tick": False,
            "periodic_live_tick": False,
            "due_periodic_node": None,
            "clock_label": "45'",
            "late_game_tick": False,
        }
        args.update(overrides)
        return select_automatic_live_update(**args)

    def test_new_event_is_persisted_before_halftime_report_and_45_minute_node(self):
        result = self.select(
            norm_status="PAUSED",
            new_event_reason="进球战况更新",
            score_changed=True,
            periodic_live_tick=True,
            due_periodic_node=45,
        )
        self.assertEqual(result, ("进球战况更新", "LIVE_TICK"))

    def test_halftime_report_is_not_repeated_after_completion(self):
        result = self.select(
            norm_status="PAUSED",
            halftime_completed=True,
            periodic_live_tick=False,
        )
        self.assertIsNone(result)

    def test_late_first_half_event_is_emitted_before_halftime_snapshot(self):
        result = self.select(
            norm_status="PAUSED",
            new_event_reason="黄牌警告战况更新",
        )
        self.assertEqual(result, ("黄牌警告战况更新", "LIVE_TICK"))

    def test_halftime_report_is_emitted_on_following_poll_after_event(self):
        result = self.select(
            norm_status="PAUSED",
            new_event_reason=None,
            halftime_completed=False,
            score_changed=False,
        )
        self.assertEqual(result, ("中场复盘与下半场预测", "HALFTIME"))

    def test_new_event_after_halftime_still_triggers_live_update(self):
        result = self.select(
            norm_status="IN_PLAY",
            halftime_completed=True,
            new_event_reason="进球战况更新",
        )
        self.assertEqual(result, ("进球战况更新", "LIVE_TICK"))

    def test_second_half_restart_keeps_its_own_trigger(self):
        result = self.select(
            norm_status="IN_PLAY",
            halftime_completed=True,
            second_half_restart_tick=True,
        )
        self.assertEqual(result, ("下半场开球节点", "LIVE_TICK"))

    def test_periodic_node_is_used_when_no_higher_priority_trigger_exists(self):
        result = self.select(
            norm_status="IN_PLAY",
            periodic_live_tick=True,
            due_periodic_node=60,
            clock_label="60'",
        )
        self.assertEqual(result, ("60分钟固定节点战况更新 (60')", "LIVE_TICK"))

    def test_30_minute_node_remains_due_after_event_report_is_drained(self):
        event_result = self.select(
            norm_status="IN_PLAY",
            new_event_reason="进球战况更新",
            periodic_live_tick=True,
            due_periodic_node=30,
            clock_label="38'",
        )
        self.assertEqual(event_result, ("进球战况更新", "LIVE_TICK"))
        periodic_result = self.select(
            norm_status="IN_PLAY",
            new_event_reason=None,
            periodic_live_tick=True,
            due_periodic_node=30,
            clock_label="38'",
        )
        self.assertEqual(
            periodic_result, ("30分钟固定节点战况更新 (38')", "LIVE_TICK")
        )



class LiveEventReconciliationTests(unittest.TestCase):
    def setUp(self):
        self.goal = {
            "uid": "goal-33", "type": "goal", "side_key": "AWAY",
            "is_own_goal": False, "clock": "33'",
        }
        self.yellow = {
            "uid": "yellow-38", "type": "yellow_card", "side_key": "HOME",
            "clock": "38'",
        }

    def test_mixed_events_are_kept_in_one_report_batch(self):
        award = {"uid": "penalty-award-50", "type": "penalty_awarded",
                 "side_key": "HOME", "clock": "50'", "penalty_reason_category": "handball"}
        penalty_goal = {"uid": "penalty-goal-51", "type": "goal",
                        "side_key": "HOME", "clock": "51'", "is_penalty": True}
        selected = select_unseen_event_batch([award, penalty_goal, self.yellow])
        self.assertEqual([event["uid"] for event in selected],
                         ["penalty-award-50", "penalty-goal-51", "yellow-38"])

    def test_goal_and_yellow_are_both_preserved_in_same_batch(self):
        selected = select_unseen_event_batch([self.goal, self.yellow])
        self.assertEqual([event["uid"] for event in selected], ["goal-33", "yellow-38"])

    def test_reported_goal_is_not_replayed_when_provider_uid_changes(self):
        old_goal = dict(self.goal, uid="old-provider-id", text_cn="⚽ 33' [客队] Player 进球")
        reissued_goal = dict(self.goal, uid="new-provider-id", text_cn="⚽ 33' [客队] Player 进球")
        reported = {"stage_label": "进球战况更新",
                    "top_scores": {"_dfis_meta": {"new_events": [old_goal]}}}
        reported_keys = reported_event_identity_keys([reported])
        self.assertIn(event_identity_key(reissued_goal), reported_keys)
        candidates = [
            event for event in [reissued_goal]
            if event_identity_key(event) not in reported_keys
        ]
        self.assertEqual(candidates, [])

    def test_event_identity_ignores_provider_uid_and_wording_changes(self):
        a = dict(self.goal, uid="id-a", text_cn="⚽ 33' [客队] Player 进球")
        b = dict(self.goal, uid="id-b", text_cn="⚽ 33' [客队] Different label")
        self.assertEqual(event_identity_key(a), event_identity_key(b))

    def test_stat_yellow_identity_matches_later_concrete_yellow_event(self):
        synthetic = {
            "type": "yellow_card", "side_key": "HOME", "clock": "55'",
            "text_cn": "🟨 55' [主队] 新增黄牌",
        }
        concrete = {
            "type": "yellow_card", "side_key": "HOME", "clock": "55'",
            "text_cn": "🟨 55' [主队] Player 黄牌",
        }
        self.assertEqual(event_identity_key(synthetic), event_identity_key(concrete))

    def test_stoppage_time_yellow_matches_base_minute_fallback(self):
        synthetic = {
            "type": "yellow_card", "side_key": "HOME", "clock": "90'",
            "source": "cumulative_card_stat",
        }
        concrete = {
            "type": "yellow_card", "side_key": "HOME", "clock": "90'+1",
            "uid": "yc-90-1", "player": "Arnau Campeny",
        }
        self.assertEqual(event_identity_key(synthetic), event_identity_key(concrete))

    def test_stoppage_time_concrete_yellow_blocks_stat_fallback(self):
        concrete = {
            "type": "yellow_card", "side_key": "HOME", "clock": "90'+1",
            "uid": "yc-90-1", "player": "Arnau Campeny",
        }
        generated = synthesize_yellow_card_events(
            stats={"yellow_h": 2, "yellow_a": 1},
            prev_meta={"yellow_h": 1, "yellow_a": 1},
            minute=90, clock_label="90'",
            existing_events=[concrete],
        )
        self.assertEqual(generated, [])

    def test_yellow_card_stat_increase_creates_live_event(self):
        generated = synthesize_yellow_card_events(
            stats={"yellow_h": 2, "yellow_a": 1},
            prev_meta={"yellow_h": 1, "yellow_a": 1},
            minute=55,
            clock_label="55'",
        )
        self.assertEqual(len(generated), 1)
        self.assertEqual(generated[0]["type"], "yellow_card")
        self.assertEqual(generated[0]["side_key"], "HOME")
        self.assertIn("55'", generated[0]["text_cn"])

    def test_yellow_card_fallback_does_not_duplicate_concrete_event(self):
        concrete = {"type": "yellow_card", "side_key": "HOME", "clock": "55'"}
        generated = synthesize_yellow_card_events(
            stats={"yellow_h": 2, "yellow_a": 1},
            prev_meta={"yellow_h": 1, "yellow_a": 1},
            minute=55,
            clock_label="55'",
            existing_events=[concrete],
        )
        self.assertEqual(generated, [])

    def test_previously_reported_penalty_award_is_not_recovered_again(self):
        award = {"uid": "penalty-award-50", "type": "penalty_awarded",
                 "side_key": "HOME", "clock": "50'"}
        reported = {"stage_label": "点球判罚战况更新",
                    "top_scores": {"_dfis_meta": {"new_events": [award]}}}
        self.assertEqual(unreported_events_from_snapshots([reported]), [])

    def test_old_mixed_snapshot_recovers_the_unreported_yellow_card(self):
        mixed_snapshot = {
            "stage_label": "进球战况更新",
            "top_scores": {"_dfis_meta": {"new_events": [self.goal, self.yellow]}},
        }
        backlog = unreported_events_from_snapshots([mixed_snapshot])
        self.assertEqual([event["uid"] for event in backlog], ["yellow-38"])

        yellow_snapshot = {
            "stage_label": "黄牌警告战况更新",
            "top_scores": {"_dfis_meta": {"new_events": [self.yellow]}},
        }
        self.assertEqual(
            unreported_events_from_snapshots([mixed_snapshot, yellow_snapshot]), []
        )

    def test_manual_report_counts_all_included_events_as_reported(self):
        manual_snapshot = {
            "stage_label": "强制刷新·即时战况解读",
            "top_scores": {
                "_dfis_meta": {
                    "is_manual_force": True,
                    "new_events": [self.goal, self.yellow],
                }
            },
        }
        self.assertEqual(unreported_events_from_snapshots([manual_snapshot]), [])

    def test_snapshot_event_ledger_is_deduplicated(self):
        snapshot = {
            "stage_label": "进球战况更新",
            "top_scores": {"_dfis_meta": {"new_events": [self.goal, self.goal]}},
        }
        self.assertEqual(
            [event["uid"] for event in events_from_snapshots([snapshot])], ["goal-33"]
        )

    def test_stale_score_is_raised_to_credited_goal_event_score(self):
        self.assertEqual(
            reconcile_score_from_events(0, 0, [self.goal]), (0, 1)
        )

    def test_same_goal_with_changed_provider_uid_is_counted_once(self):
        first = dict(self.goal, uid="provider-goal-old", player="Player A")
        reissued = dict(self.goal, uid="provider-goal-new", player="Player A")
        self.assertEqual(
            reconcile_score_from_events(0, 0, [first, reissued]), (0, 1)
        )

    def test_later_concrete_goal_replaces_synthetic_placeholder(self):
        placeholder = {
            "uid": "score-reconciled-goal:espn_123:HOME:1",
            "type": "goal", "side_key": "HOME", "clock": "89'",
            "player": "进球球员待数据源确认",
            "synthetic_score_reconciliation": True, "score_index": 1,
        }
        concrete = {
            "uid": "provider-goal-88", "type": "goal", "side_key": "HOME",
            "clock": "88'", "player": "Player A",
        }
        self.assertEqual(
            reconcile_score_from_events(0, 0, [placeholder, concrete]), (1, 0)
        )

    def test_only_unmatched_synthetic_goal_placeholders_remain_counted(self):
        first_placeholder = {
            "uid": "score-reconciled-goal:espn_123:AWAY:1",
            "type": "goal", "side_key": "AWAY", "clock": "70'",
            "synthetic_score_reconciliation": True, "score_index": 1,
        }
        second_placeholder = {
            "uid": "score-reconciled-goal:espn_123:AWAY:2",
            "type": "goal", "side_key": "AWAY", "clock": "71'",
            "synthetic_score_reconciliation": True, "score_index": 2,
        }
        concrete = {
            "uid": "provider-goal-70", "type": "goal", "side_key": "AWAY",
            "clock": "70'", "player": "Player A",
        }
        self.assertEqual(
            reconcile_score_from_events(
                0, 0, [first_placeholder, second_placeholder, concrete]
            ),
            (0, 2),
        )

    def test_distinct_scorers_in_the_same_minute_remain_two_goals(self):
        first = dict(self.goal, uid="goal-a", player="Player A")
        second = dict(self.goal, uid="goal-b", player="Player B")
        self.assertEqual(
            reconcile_score_from_events(0, 0, [first, second]), (0, 2)
        )

    def test_own_goal_is_credited_to_the_opposing_side(self):
        own_goal = {
            "uid": "own-40", "type": "goal", "side_key": "HOME",
            "is_own_goal": True, "clock": "40'",
        }
        self.assertEqual(
            reconcile_score_from_events(0, 0, [own_goal]), (0, 1)
        )

    def test_later_event_clock_overrides_stale_scoreboard_clock(self):
        self.assertEqual(
            reconcile_clock_from_events(31, "31'", [self.yellow]), (38, "38'")
        )

    def test_bare_event_minute_is_accepted(self):
        event = {"uid": "yellow-40", "type": "yellow_card", "side_key": "HOME",
                 "clock": "40"}
        self.assertEqual(
            reconcile_clock_from_events(31, "31'", [event]), (40, "40")
        )

    def test_stoppage_time_is_preserved_and_used_as_elapsed_minute(self):
        event = {"uid": "goal-45+2", "type": "goal", "side_key": "AWAY",
                 "is_own_goal": False, "clock": "45+2'"}
        self.assertEqual(
            reconcile_clock_from_events(45, "45'", [event]), (47, "45+2'")
        )


if __name__ == "__main__":
    unittest.main()



class HalftimeStatusDetectionTests(unittest.TestCase):
    def test_detects_halftime_in_description_when_name_stays_in_progress(self):
        status = {
            "period": 1,
            "type": {
                "name": "STATUS_IN_PROGRESS",
                "description": "Halftime",
                "detail": "Halftime",
                "shortDetail": "HT",
                "state": "in",
            },
        }
        self.assertTrue(is_halftime_status(status))

    def test_period_two_overrides_stale_halftime_wording(self):
        status = {"period": 2, "type": {"name": "STATUS_IN_PROGRESS",
                  "description": "Halftime", "detail": "Halftime", "state": "in"}}
        self.assertFalse(is_halftime_status(status))

    def test_detects_halftime_in_detail_field(self):
        status = {
            "type": {
                "name": "STATUS_IN_PROGRESS",
                "detail": "Half Time",
                "state": "in",
            }
        }
        self.assertTrue(is_halftime_status(status))

    def test_does_not_pause_normal_first_half(self):
        status = {
            "period": 1,
            "type": {
                "name": "STATUS_IN_PROGRESS",
                "description": "In Progress",
                "detail": "12:34",
                "shortDetail": "13'",
                "state": "in",
            },
        }
        self.assertFalse(is_halftime_status(status))

    def test_does_not_pause_second_half(self):
        status = {
            "period": 2,
            "type": {
                "name": "STATUS_IN_PROGRESS",
                "description": "In Progress",
                "detail": "Second Half",
                "shortDetail": "47'",
                "state": "in",
            },
        }
        self.assertFalse(is_halftime_status(status))
