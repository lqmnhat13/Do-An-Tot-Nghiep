"""Nhãn mức nguy cơ trên HUD phải khớp tầng xử lý (phản biện SSRC 444, phiếu B).

UNDETERMINED (dữ liệu không tin cậy) không được hiện thành "NGUY CO THAP"; NO_ALERT có nhãn riêng.
"""
import time
import unittest
from dataclasses import replace
from unittest.mock import patch

import cv2
import numpy as np

from src.contracts.detection import BoundingBox, Detection, DetectionResult
from src.contracts.frame_packet import FramePacket
from src.contracts.risk import DataQuality, Direction, RiskAssessment, RiskLevel
from src.ui.hud_renderer import HUDRenderer


def make_assessment(level, quality=DataQuality.VALID):
    now = time.monotonic()
    return RiskAssessment(1, "ghế", Direction.CENTER, level, quality, 0.5, "ở gần", "test", now, now + 1)


class TestHUDRiskLabels(unittest.TestCase):
    def test_label_for_each_level(self):
        expected = {
            RiskLevel.HIGH: "NGUY CO CAO",
            RiskLevel.MEDIUM: "TRUNG BINH",
            RiskLevel.LOW: "NGUY CO THAP",
            RiskLevel.NO_ALERT: "KHONG CANH BAO",
            RiskLevel.UNDETERMINED: "CHUA XAC DINH",
        }
        for level, text in expected.items():
            with self.subTest(level=level):
                self.assertEqual(HUDRenderer.risk_label(make_assessment(level))[2], text)

    def test_unreliable_data_is_never_shown_as_low_risk(self):
        for quality in (DataQuality.STALE, DataQuality.DEGRADED, DataQuality.UNAVAILABLE):
            for level in (RiskLevel.LOW, RiskLevel.NO_ALERT, RiskLevel.UNDETERMINED, RiskLevel.MEDIUM):
                with self.subTest(quality=quality, level=level):
                    self.assertEqual(HUDRenderer.risk_label(make_assessment(level, quality))[2],
                                     "CHUA XAC DINH")

    def test_undetermined_color_differs_from_low_risk(self):
        low = HUDRenderer.risk_label(make_assessment(RiskLevel.LOW))[0]
        und = HUDRenderer.risk_label(make_assessment(RiskLevel.UNDETERMINED))[0]
        self.assertNotEqual(low, und)

    def test_no_label_ever_says_safe(self):
        for level in RiskLevel:
            for quality in DataQuality:
                self.assertNotIn("AN TOAN", HUDRenderer.risk_label(make_assessment(level, quality))[2])

    def test_rendered_frame_shows_undetermined_label(self):
        packet = FramePacket(1, "cam", np.full((480, 640, 3), 100, np.uint8), (640, 480), time.monotonic())
        det = DetectionResult([Detection("chair", .9, BoundingBox(200, 150, 400, 350), track_id=1)],
                              1, time.monotonic(), 10.0)
        assessment = replace(make_assessment(RiskLevel.UNDETERMINED, DataQuality.STALE), proximity_desc="chưa rõ")
        snapshot = {"packet": packet, "detection": det, "depth": None, "assessments": [assessment],
                    "mode": "DEGRADED", "selected_mode": "WARNING", "metrics": {}}
        drawn = []
        real_put = cv2.putText

        def capture(img, text, *args, **kwargs):
            drawn.append(text)
            return real_put(img, text, *args, **kwargs)

        with patch("src.ui.hud_renderer.cv2.putText", side_effect=capture):
            HUDRenderer(target_width=800, target_height=600).render(snapshot)
        labels = [t for t in drawn if t.startswith("GHE |")]
        self.assertEqual(len(labels), 1)
        self.assertIn("CHUA XAC DINH", labels[0])
        self.assertNotIn("NGUY CO THAP", " ".join(drawn))


if __name__ == "__main__":
    unittest.main()
