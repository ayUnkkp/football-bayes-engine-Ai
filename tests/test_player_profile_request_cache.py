import asyncio
import unittest

import app


class FakeResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self.payload = payload
        self.content = b"[]" if payload == [] else b"{}"

    def json(self):
        return self.payload


class CountingClient:
    def __init__(self):
        self.urls = []

    async def get(self, url, **kwargs):
        self.urls.append(url)
        if "/rest/v1/player_profile_archive" in url:
            return FakeResponse(200, [])
        return FakeResponse(404, {})


class PlayerProfileRequestCacheTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        app._PLAYER_PROFILE_CACHE.clear()
        app._PLAYER_PROFILE_NEGATIVE_CACHE.clear()
        app._PLAYER_PROFILE_FETCH_LOCKS.clear()
        self.summary = {
            "rosters": [{
                "roster": [{
                    "athlete": {
                        "id": "test-athlete-9001",
                        "displayName": "Cache Test Player",
                    }
                }]
            }]
        }

    async def test_missing_profile_is_not_queried_again_during_negative_ttl(self):
        client = CountingClient()

        await app.fetch_espn_player_profiles(client, "eng.1", self.summary, {})
        first_request_count = len(client.urls)
        self.assertEqual(first_request_count, 5)  # one archive read + four ESPN endpoints
        self.assertIn(
            "select=profile_data,collected_at",
            next(url for url in client.urls if "/rest/v1/player_profile_archive" in url),
        )

        await app.fetch_espn_player_profiles(client, "eng.1", self.summary, {})
        self.assertEqual(len(client.urls), first_request_count)

    async def test_concurrent_match_requests_share_one_player_lookup(self):
        client = CountingClient()

        await asyncio.gather(
            app.fetch_espn_player_profiles(client, "eng.1", self.summary, {}),
            app.fetch_espn_player_profiles(client, "eng.1", self.summary, {}),
        )

        self.assertEqual(len(client.urls), 5)
        self.assertEqual(
            len([url for url in client.urls if "/rest/v1/player_profile_archive" in url]),
            1,
        )


if __name__ == "__main__":
    unittest.main()
