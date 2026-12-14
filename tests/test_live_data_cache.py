import asyncio
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import app


class LiveDataCacheTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        app._DFIS_LIVE_DATA_CACHE = None
        app._DFIS_LIVE_DATA_CACHE_AT = None
        app._DFIS_LIVE_DATA_CACHE_LOCK = asyncio.Lock()

    async def test_cached_path_reuses_the_same_complete_mutable_working_set(self):
        payload = ({"match-1": {"status": "SCHEDULED"}}, {"match-1": []}, {"Team": {"rating": 1.0}})
        with patch.object(app, "_load_existing_data_uncached", new=AsyncMock(return_value=payload)) as loader:
            first = await app.fetch_existing_data(None, use_cache=True)
            first[0]["match-1"]["status"] = "IN_PLAY"
            first[1]["match-1"].append({"minute": 15})
            second = await app.fetch_existing_data(None, use_cache=True)

        self.assertIs(first, second)
        self.assertEqual(second[0]["match-1"]["status"], "IN_PLAY")
        self.assertEqual(len(second[1]["match-1"]), 1)
        loader.assert_awaited_once()

    async def test_concurrent_cache_misses_are_single_flight(self):
        payload = ({}, {}, {})
        entered = asyncio.Event()

        async def slow_load(_client):
            entered.set()
            await asyncio.sleep(0.02)
            return payload

        with patch.object(app, "_load_existing_data_uncached", side_effect=slow_load) as loader:
            first, second = await asyncio.gather(
                app.fetch_existing_data(None, use_cache=True),
                app.fetch_existing_data(None, use_cache=True),
            )

        self.assertIs(first, second)
        self.assertEqual(loader.await_count, 1)
        self.assertTrue(entered.is_set())

    async def test_expired_cache_is_reloaded(self):
        old_payload = ({"old": {}}, {}, {})
        new_payload = ({"new": {}}, {}, {})
        app._DFIS_LIVE_DATA_CACHE = old_payload
        app._DFIS_LIVE_DATA_CACHE_AT = (
            datetime.now(timezone.utc) - app._DFIS_LIVE_DATA_CACHE_TTL - timedelta(seconds=1)
        )

        with patch.object(app, "_load_existing_data_uncached", new=AsyncMock(return_value=new_payload)) as loader:
            result = await app.fetch_existing_data(None, use_cache=True)

        self.assertIs(result, new_payload)
        loader.assert_awaited_once()

    async def test_force_refresh_reloads_even_a_fresh_cache(self):
        old_payload = ({"old": {}}, {}, {})
        new_payload = ({"new": {}}, {}, {})
        app._DFIS_LIVE_DATA_CACHE = old_payload
        app._DFIS_LIVE_DATA_CACHE_AT = datetime.now(timezone.utc)

        with patch.object(app, "_load_existing_data_uncached", new=AsyncMock(return_value=new_payload)) as loader:
            result = await app.fetch_existing_data(None, use_cache=True, force_refresh=True)

        self.assertIs(result, new_payload)
        loader.assert_awaited_once()

    async def test_default_read_path_bypasses_the_mutable_cache(self):
        cached_payload = ({"cached": {}}, {}, {})
        fresh_payload = ({"fresh": {}}, {}, {})
        app._DFIS_LIVE_DATA_CACHE = cached_payload
        app._DFIS_LIVE_DATA_CACHE_AT = datetime.now(timezone.utc)

        with patch.object(app, "_load_existing_data_uncached", new=AsyncMock(return_value=fresh_payload)) as loader:
            result = await app.fetch_existing_data(None)

        self.assertIs(result, fresh_payload)
        self.assertIs(app._DFIS_LIVE_DATA_CACHE, cached_payload)
        loader.assert_awaited_once()

    def test_daily_cache_ttl_covers_midnight_refresh_cycle(self):
        self.assertGreaterEqual(app._DFIS_LIVE_DATA_CACHE_TTL, timedelta(hours=24))

    def test_nightly_refresh_requires_complete_scoreboards_and_no_live_matches(self):
        # 00:30 in Europe/Rome on 14 Dec 2026.
        at_night_utc = datetime(2026, 12, 13, 23, 30, tzinfo=timezone.utc)
        self.assertTrue(app._should_run_nightly_maintenance(
            at_night_utc,
            scoreboard_complete=True,
            has_live_matches=False,
            attempted_local_date="2026-12-13",
        ))
        self.assertFalse(app._should_run_nightly_maintenance(
            at_night_utc,
            scoreboard_complete=False,
            has_live_matches=False,
            attempted_local_date="2026-12-13",
        ))
        self.assertFalse(app._should_run_nightly_maintenance(
            at_night_utc,
            scoreboard_complete=True,
            has_live_matches=True,
            attempted_local_date="2026-12-13",
        ))
        self.assertFalse(app._should_run_nightly_maintenance(
            at_night_utc,
            scoreboard_complete=True,
            has_live_matches=False,
            attempted_local_date="2026-12-14",
        ))
        self.assertFalse(app._should_run_nightly_maintenance(
            datetime(2026, 12, 14, 2, 0, tzinfo=timezone.utc),
            scoreboard_complete=True,
            has_live_matches=False,
            attempted_local_date="2026-12-13",
        ))

    def test_nightly_refresh_is_not_retried_after_an_attempt_on_same_day(self):
        at_night_utc = datetime(2026, 12, 13, 23, 45, tzinfo=timezone.utc)
        self.assertFalse(app._should_run_nightly_maintenance(
            at_night_utc,
            scoreboard_complete=True,
            has_live_matches=False,
            attempted_local_date="2026-12-14",
        ))

    async def test_scheduler_updates_are_written_through_to_cached_match_rows(self):
        matches = {"match-1": {"match_id": "match-1", "status": "SCHEDULED"}}
        app._DFIS_LIVE_DATA_CACHE = (matches, {}, {})

        app.update_cached_match_rows([
            {"match_id": "match-1", "status": "IN_PLAY", "home_score": 1},
            {"match_id": "match-2", "status": "SCHEDULED", "home_score": 0},
        ])

        self.assertEqual(matches["match-1"]["status"], "IN_PLAY")
        self.assertEqual(matches["match-1"]["home_score"], 1)
        self.assertEqual(matches["match-2"]["status"], "SCHEDULED")


if __name__ == "__main__":
    unittest.main()
