import unittest

from learning_queue import finished_matches_pending_learning


class FinishedLearningQueueTests(unittest.TestCase):
    def test_returns_only_finished_unlearned_rows(self):
        rows = [
            {"match_id": "a", "status": "FINISHED", "is_learned": False, "match_date": "2026-12-10"},
            {"match_id": "b", "status": "IN_PLAY", "is_learned": False},
            {"match_id": "c", "status": "FINISHED", "is_learned": True},
            {"match_id": "d", "status": "SCHEDULED", "is_learned": False},
        ]
        self.assertEqual(
            [row["match_id"] for row in finished_matches_pending_learning(rows)],
            ["a"],
        )

    def test_scoreboard_processed_match_is_still_retried_until_db_confirms_learning(self):
        rows = [
            {"match_id": "a", "status": "FINISHED", "is_learned": False},
            {"match_id": "b", "status": "FINISHED", "is_learned": False},
        ]
        self.assertEqual(
            [row["match_id"] for row in finished_matches_pending_learning(rows)],
            ["a", "b"],
        )

    def test_orders_pending_matches_deterministically(self):
        rows = [
            {"match_id": "b", "status": "FINISHED", "match_date": "2026-12-12"},
            {"match_id": "a", "status": "FINISHED", "match_date": "2026-12-11"},
        ]
        self.assertEqual(
            [row["match_id"] for row in finished_matches_pending_learning(rows)],
            ["a", "b"],
        )


if __name__ == "__main__":
    unittest.main()
