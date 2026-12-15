"""Regression tests for AI match-report timeline boundaries."""

import unittest

from app import _prematch_report_contains_live_timeline


class PrematchTimelineGuardTests(unittest.TestCase):
    def test_rejects_live_commentary_in_prematch_report(self):
        samples = [
            "随着主裁判一声哨响，这场比赛正式拉开帷幕。",
            "目前场上比分依然是0-0，双方正在通过前期的试探寻找节奏。",
            "比赛来到第23分钟，主队开始加强压迫。",
            "上半场双方踢得十分谨慎。",
        ]
        for sample in samples:
            with self.subTest(sample=sample):
                self.assertTrue(_prematch_report_contains_live_timeline(sample))

    def test_allows_legitimate_prematch_forecast(self):
        samples = [
            "预计开场后主队会尝试通过边路推进。",
            "如果客队采取高位压迫，主队可能更多利用身后空间。",
            "双方尚未开球，最终首发仍需等待官方确认。",
            "本场预计会是一场节奏谨慎的淘汰赛。",
        ]
        for sample in samples:
            with self.subTest(sample=sample):
                self.assertFalse(_prematch_report_contains_live_timeline(sample))


if __name__ == "__main__":
    unittest.main()
