"""Hàm tìm thời điểm bắt đầu tiếng trong scripts/do_tre_am_thanh.py (không cần micro)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from do_tre_am_thanh import onset  # noqa: E402


def envelope(level_at):
    times = np.arange(0, 1.5, 0.01)
    return times, np.array([level_at(t) for t in times])


class TestOnset(unittest.TestCase):
    def test_detects_sustained_sound(self):
        t, r = envelope(lambda x: 0.2 if x >= 0.43 else 0.015)
        t_on, _ = onset(t, r, floor=0.015, factor=3.0, min_abs=0.01, min_run=5, pre_max=0.03)
        self.assertAlmostEqual(t_on, 0.43, places=2)

    def test_ignores_short_noise_burst(self):
        def level(x):
            if 0.10 <= x < 0.13:      # tiếng gõ 30 ms
                return 0.3
            return 0.2 if x >= 0.60 else 0.015
        t, r = envelope(level)
        t_on, _ = onset(t, r, floor=0.015, factor=3.0, min_abs=0.01, min_run=5, pre_max=0.03)
        self.assertAlmostEqual(t_on, 0.60, places=2)

    def test_threshold_follows_loud_background(self):
        t, r = envelope(lambda x: 0.05)   # nền ồn đều, không có cảnh báo
        t_on, thr = onset(t, r, floor=0.05, factor=3.0, min_abs=0.01, min_run=5, pre_max=0.06)
        self.assertIsNone(t_on)
        self.assertGreaterEqual(thr, 0.15)


if __name__ == "__main__":
    unittest.main()
