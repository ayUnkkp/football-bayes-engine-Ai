import asyncio
import unittest

from update_priority import ManualPriorityGate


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


if __name__ == "__main__":
    unittest.main()
