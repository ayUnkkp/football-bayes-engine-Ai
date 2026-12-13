import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import ml_training_cache as cache


class TrainingCacheTests(unittest.TestCase):
    def setUp(self):
        cache.clear_training_cache()
        self.now = datetime(2026, 12, 13, 9, 0, tzinfo=timezone.utc)
        self.rows = [
            {"match_id": "m2", "match_date": "2026-12-12T20:00:00Z"},
            {"match_id": "m1", "match_date": "2026-12-11T20:00:00Z"},
        ]

    def tearDown(self):
        cache.clear_training_cache()

    def test_reuses_same_fit_inside_ttl(self):
        with patch.object(cache, "train_residual_model", return_value={"fit": 1}) as residual, \
             patch.object(cache, "train_probability_calibrator", return_value={"cal": 1}) as calibrator:
            first = cache.train_models_cached(self.rows, "2026-01-01T00:00:00Z", self.now)
            second = cache.train_models_cached(self.rows, "2026-01-01T00:00:00Z",
                                               self.now + timedelta(minutes=1))
        self.assertEqual(first, ({"fit": 1}, {"cal": 1}, False))
        self.assertEqual(second, ({"fit": 1}, {"cal": 1}, True))
        residual.assert_called_once()
        calibrator.assert_called_once()

    def test_new_archive_sample_forces_refit(self):
        with patch.object(cache, "train_residual_model", side_effect=[{"fit": 1}, {"fit": 2}]) as residual, \
             patch.object(cache, "train_probability_calibrator", side_effect=[{"cal": 1}, {"cal": 2}]) as calibrator:
            cache.train_models_cached(self.rows, "epoch", self.now)
            updated = self.rows + [{"match_id": "m0", "match_date": "2026-12-10T20:00:00Z"}]
            result = cache.train_models_cached(updated, "epoch", self.now + timedelta(seconds=30))
        self.assertEqual(result, ({"fit": 2}, {"cal": 2}, False))
        self.assertEqual(residual.call_count, 2)
        self.assertEqual(calibrator.call_count, 2)

    def test_ttl_forces_refit_even_if_fingerprint_is_unchanged(self):
        with patch.object(cache, "train_residual_model", return_value={"fit": 1}) as residual, \
             patch.object(cache, "train_probability_calibrator", return_value={"cal": 1}) as calibrator:
            cache.train_models_cached(self.rows, "epoch", self.now)
            result = cache.train_models_cached(self.rows, "epoch",
                                               self.now + timedelta(minutes=4))
        self.assertFalse(result[2])
        self.assertEqual(residual.call_count, 2)
        self.assertEqual(calibrator.call_count, 2)


if __name__ == "__main__":
    unittest.main()
