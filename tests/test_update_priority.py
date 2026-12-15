import asyncio

from update_priority import ManualPriorityGate


def test_manual_request_takes_over_at_safe_boundary_and_pauses_new_ticks():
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
        assert gate.manual_pending
        assert not manual_started.is_set()

        paused = await gate.run_automatic(
            lambda: asyncio.sleep(0, result="should-not-run")
        )
        assert paused["status"] == "paused_for_manual_update"
        assert not manual_started.is_set()

        finish_automatic.set()
        assert await automatic_task == "automatic-finished-current-write"
        assert await manual_task == "manual-finished"
        assert manual_started.is_set()
        assert not gate.manual_pending

        resumed = await gate.run_automatic(
            lambda: asyncio.sleep(0, result="automatic-resumed")
        )
        assert resumed == "automatic-resumed"

    asyncio.run(scenario())
