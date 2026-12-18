import asyncio
import unittest
from datetime import datetime, timedelta, timezone

from update_priority import ManualPriorityGate, select_model_refresh_batch


class ManualPriorityGateTests(unittest.TestCase):
    def test_manual_request_takes_over_at_safe_boundary_and_pauses_new_ticks(self):
        async def scenario():
            gate = ManualPriorityGate()
            automatic_started = asyncio.Event()
            finish_automatic = asyncio.Event()
            manual_started = asyncio.Event()

            async def automatic_operation():
                automatic_started.set()
                await finish_automatic.wait()
                return "automatic-finished-current-write"

            async def manual_operation():
                manual_started.set()
                return "manual-finished"

            automatic_task = asyncio.create_task(
                gate.run_automatic(automatic_operation)
            )
            await automatic_started.wait()

            manual_task = asyncio.create_task(gate.run_manual(manual_operation))
            await asyncio.sleep(0)
            self.assertTrue(gate.manual_pending)
            self.assertFalse(manual_started.is_set())

            paused = await gate.run_automatic(
                lambda: asyncio.sleep(0, result="should-not-run")
            )
            self.assertEqual(paused["status"], "paused_for_manual_update")
            self.assertFalse(manual_started.is_set())

            finish_automatic.set()
            self.assertEqual(
                await automatic_task, "automatic-finished-current-write"
            )
            self.assertEqual(await manual_task, "manual-finished")
            self.assertTrue(manual_started.is_set())
            self.assertFalse(gate.manual_pending)

            resumed = await gate.run_automatic(
                lambda: asyncio.sleep(0, result="automatic-resumed")
            )
            self.assertEqual(resumed, "automatic-resumed")

        asyncio.run(scenario())


class ModelRefreshBatchTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
        self.events = {
            "later": {"state": {"status": "SCHEDULED", "match_date": "2026-12-20T12:00:00Z"}},
            "early": {"state": {"status": "SCHEDULED", "match_date": "2026-12-19T12:00:00Z"}},
            "middle": {"state": {"status": "SCHEDULED", "match_date": "2026-12-19T18:00:00Z"}},
        }
        self.states = {
            key: {"last_pred_at": "2026-12-18T06:00:00Z"}
            for key in self.events
        }

    def test_batch_is_bounded_and_sorted_by_kickoff(self):
        selected, expired = select_model_refresh_batch(
            pending_ids=self.events,
            event_records=self.events,
            state_map=self.states,
            attempted_at={},
            now_utc=self.now,
            batch_size=2,
        )
        self.assertEqual(selected, ["early", "middle"])
        self.assertEqual(expired, [])

    def test_retry_cooldown_does_not_consume_batch_slots(self):
        selected, expired = select_model_refresh_batch(
            pending_ids=self.events,
            event_records=self.events,
            state_map=self.states,
            attempted_at={"early": self.now - timedelta(minutes=2)},
            now_utc=self.now,
            batch_size=2,
        )
        self.assertEqual(selected, ["middle", "later"])
        self.assertEqual(expired, [])

    def test_non_scheduled_and_started_fixtures_are_expired(self):
        from update_priority import select_model_refresh_batch

        events = {
            **self.events,
            "finished": {"state": {"status": "FINISHED", "match_date": "2026-12-18T10:00:00Z"}},
            "started": {"state": {"status": "SCHEDULED", "match_date": "2026-12-18T11:00:00Z"}},
        }
        states = {**self.states, "finished": {"last_pred_at": "2026-12-18T06:00:00Z"},
                  "started": {"last_pred_at": "2026-12-18T06:00:00Z"}}
        selected, expired = select_model_refresh_batch(
            pending_ids=events,
            event_records=events,
            state_map=states,
            attempted_at={},
            now_utc=self.now,
            batch_size=2,
        )
        self.assertEqual(selected, ["early", "middle"])
        self.assertEqual(set(expired), {"finished", "started"})

    def test_database_state_transition_expires_pending_refresh(self):
        events = {
            "early": self.events["early"],
            "middle": self.events["middle"],
        }
        states = {
            "early": {"status": "IN_PLAY", "last_pred_at": "2026-12-18T06:00:00Z"},
            "middle": {"status": "SCHEDULED", "last_pred_at": "2026-12-18T06:00:00Z"},
        }
        selected, expired = select_model_refresh_batch(
            pending_ids=events,
            event_records=events,
            state_map=states,
            attempted_at={},
            now_utc=self.now,
            batch_size=2,
        )
        self.assertEqual(selected, ["middle"])
        self.assertEqual(expired, ["early"])

    def test_temporarily_missing_scoreboard_row_is_kept_for_retry(self):
        selected, expired = select_model_refresh_batch(
            pending_ids={"early", "temporarily_missing"},
            event_records=self.events,
            state_map=self.states,
            attempted_at={},
            now_utc=self.now,
            batch_size=2,
        )
        self.assertEqual(selected, ["early"])
        self.assertEqual(expired, [])


if __name__ == "__main__":
    unittest.main()
