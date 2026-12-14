import unittest

from live_update_scheduler import select_automatic_live_update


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


if __name__ == "__main__":
    unittest.main()
