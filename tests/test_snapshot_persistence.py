import unittest

from snapshot_persistence import ensure_successful_writes


class FakeResponse:
    def __init__(self, status_code, text=""):
        self.status_code = status_code
        self.text = text
        self.is_error = status_code >= 400


class SnapshotPersistenceTests(unittest.TestCase):
    def test_accepts_successful_snapshot_and_match_writes(self):
        ensure_successful_writes(
            (("snapshot insert", FakeResponse(201)),
             ("match patch", FakeResponse(204))),
            "match-1",
        )

    def test_raises_with_database_error_details(self):
        with self.assertRaisesRegex(
            RuntimeError, "snapshot insert failed for match-1: HTTP 500"
        ):
            ensure_successful_writes(
                (("snapshot insert", FakeResponse(500, "database unavailable")),
                 ("match patch", FakeResponse(204))),
                "match-1",
            )

    def test_rejects_client_side_database_errors(self):
        with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
            ensure_successful_writes(
                (("snapshot insert", FakeResponse(400, "invalid payload")),),
                "match-2",
            )


if __name__ == "__main__":
    unittest.main()
