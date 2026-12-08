"""Nhận diện tiền: khung độ phân giải cao (cùng góc nhìn với pipeline) và gộp nhiều khung hình."""
import time
import unittest
from unittest.mock import MagicMock

import numpy as np

from src.audio.audio_coordinator import AudioCoordinator
from src.audio.tts_engine import TTSEngine
from src.camera.camera_manager import CameraManager
from src.contracts.frame_packet import FramePacket
from src.currency.banknote_detector import BanknoteModelUnavailable
from src.currency.currency_service import (
    UNAVAILABLE_TEXT, UNCLEAR_TEXT, UNSTABLE_TEXT, BanknoteReading, CurrencyService, combine_readings)
from src.fusion.alert_aggregator import AlertAggregator
from src.runtime.system_coordinator import SystemCoordinator


def hd_frame():
    """1280x720 có dải giữa 960 px (vùng góc nhìn 4:3 của pipeline) màu khác hai bên."""
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[:, 160:1120] = 200
    return frame


class FakeCapture:
    def __init__(self, frame):
        self.frame = frame
        self.props = {}

    def isOpened(self):
        return True

    def set(self, prop, value):
        self.props[prop] = value

    def read(self):
        time.sleep(0.01)
        return True, self.frame.copy()

    def release(self):
        pass


class TestCameraFullFrame(unittest.TestCase):
    def test_pipeline_frame_is_center_crop_and_full_frame_is_kept(self):
        cam = CameraManager(source=0, width=640, height=480, capture_width=1280, capture_height=720)
        pipeline, full = cam._split_frame(hd_frame())
        self.assertEqual(pipeline.shape, (480, 640, 3))
        self.assertTrue((pipeline > 150).all())  # chỉ vùng giữa 960x720, không lẫn hai dải bên
        self.assertEqual(full.shape, (720, 1280, 3))

    def test_without_capture_size_old_resize_kept(self):
        cam = CameraManager(source=0, width=640, height=480)
        pipeline, full = cam._split_frame(hd_frame())
        self.assertEqual(pipeline.shape, (480, 640, 3))
        self.assertFalse((pipeline > 150).all())  # co giãn cả khung như trước, không cắt
        self.assertIs(full, None)

    def test_capture_loop_publishes_both_frames(self):
        cam = CameraManager(source=0, width=640, height=480, capture_width=1280, capture_height=720)
        cam._cap = FakeCapture(hd_frame())
        cam.start()
        try:
            deadline = time.monotonic() + 2
            while cam.get_latest_full_frame() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            small, full = cam.get_latest_frame(), cam.get_latest_full_frame()
        finally:
            cam.stop()
        self.assertEqual(small.image.shape, (480, 640, 3))
        self.assertEqual(full.image.shape, (720, 1280, 3))
        self.assertEqual(full.original_size, (1280, 720))
        self.assertLessEqual(abs(full.frame_id - small.frame_id), 1)


class FakeDetector:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.shapes = []

    def detect(self, image):
        self.shapes.append(image.shape)
        item = self.outputs[min(len(self.shapes) - 1, len(self.outputs) - 1)]
        if isinstance(item, Exception):
            raise item
        return item


A = [(100000, .9)]
B = [(200000, .9)]
TWO = [(100000, .9), (50000, .8)]


class TestCombineReadings(unittest.TestCase):
    OK1 = BanknoteReading("OK", (100000,))
    OK2 = BanknoteReading("OK", (200000,))
    UNCLEAR = BanknoteReading("UNCLEAR")

    def test_rules(self):
        # Một khung đọc được chưa đủ: cần 2 khung giống nhau.
        self.assertEqual(combine_readings([self.UNCLEAR, self.OK1, self.UNCLEAR]).status, "UNSTABLE")
        self.assertEqual(combine_readings([self.OK1, self.UNCLEAR, self.OK1]).denominations, (100000,))
        self.assertEqual(combine_readings([self.OK1, self.OK2]).status, "UNSTABLE")
        # Không chọn theo đa số: một khung khác (có thể thấy tờ bị che ở khung kia) là đủ để không đọc.
        self.assertEqual(combine_readings([self.OK1, self.OK2, self.OK1]).status, "UNSTABLE")
        self.assertEqual(combine_readings([self.UNCLEAR, self.UNCLEAR]).status, "UNCLEAR")
        self.assertEqual(combine_readings([]).status, "UNCLEAR")
        self.assertEqual(combine_readings([self.OK1, BanknoteReading("UNAVAILABLE")]).status, "UNAVAILABLE")


class TestRecognizeFrames(unittest.TestCase):
    @staticmethod
    def frames(n=10):
        images = iter([np.zeros((4, 4, 3), np.uint8)] * n)
        return lambda: next(images, None)

    def run_frames(self, outputs, **kwargs):
        detector = FakeDetector(outputs)
        return CurrencyService(detector).recognize_frames(self.frames(kwargs.pop("n", 10)), **kwargs), detector

    def test_stops_after_two_consistent_reads(self):
        result, det = self.run_frames([A] * 5)
        self.assertEqual(result.text, "Một trăm nghìn đồng.")
        self.assertEqual(len(det.shapes), 2)

    def test_multiple_notes_read_with_total(self):
        result, _ = self.run_frames([TWO] * 5)
        self.assertEqual(result.text, "Hai tờ: một tờ một trăm nghìn, một tờ năm mươi nghìn. "
                                      "Tổng cộng một trăm năm mươi nghìn đồng.")
        self.assertEqual(result.reading.total, 150000)

    def test_blurry_frames_then_two_clear_frames(self):
        result, det = self.run_frames([[], [], B, B])
        self.assertEqual(result.text, "Hai trăm nghìn đồng.")
        self.assertEqual(len(det.shapes), 4)

    def test_disagreeing_frames_are_unstable(self):
        # Khung thứ hai thấy thêm một tờ (vừa đưa vào): không đoán tổng.
        result, det = self.run_frames([A, TWO, A, A])
        self.assertEqual(result.text, UNSTABLE_TEXT)
        self.assertEqual(len(det.shapes), 2)  # mâu thuẫn rồi thì dừng, đọc thêm cũng không thành OK

    def test_nothing_seen_uses_max_frames(self):
        result, det = self.run_frames([[]], max_frames=3)
        self.assertEqual(result.text, UNCLEAR_TEXT)
        self.assertEqual(len(det.shapes), 3)

    def test_model_unavailable_stops_at_once(self):
        result, det = self.run_frames([BanknoteModelUnavailable("thiếu tệp")])
        self.assertEqual(result.text, UNAVAILABLE_TEXT)
        self.assertEqual(len(det.shapes), 1)

    def test_stops_on_stop_request_missing_frame_or_budget(self):
        result, det = self.run_frames([A], should_stop=lambda: True)
        self.assertTrue(result.cancelled)
        self.assertEqual(det.shapes, [])
        result, det = self.run_frames([A], n=1)
        self.assertEqual(result.text, UNSTABLE_TEXT)  # một khung thấy tiền chưa đủ để đọc
        self.assertEqual(len(det.shapes), 1)
        result, det = self.run_frames([A], budget_sec=0.0)
        self.assertEqual(len(det.shapes), 1)  # luôn đọc ít nhất một khung

    def test_cancel_during_last_frame_is_not_spoken(self):
        calls = {"n": 0}

        def stop():
            calls["n"] += 1
            return calls["n"] > 2  # huỷ sau khi khung thứ 2 đã đọc xong
        result, _ = self.run_frames([A] * 3, should_stop=stop)
        self.assertTrue(result.cancelled)


class TestMoneyModeUsesFullFrame(unittest.TestCase):
    def test_money_reads_full_resolution_frames(self):
        engine = MagicMock(spec=TTSEngine)
        engine.is_speaking.return_value = False
        audio = AudioCoordinator(engine)
        audio.wait_until_idle = MagicMock(return_value=True)
        counter = {"id": 0}

        def packet(size):
            counter["id"] += 1
            w, h = size
            return FramePacket(counter["id"], "cam", np.zeros((h, w, 3), np.uint8), (w, h), time.monotonic())
        camera = MagicMock()
        camera.get_latest_frame.side_effect = lambda: packet((640, 480))
        camera.get_latest_full_frame.side_effect = lambda: packet((1280, 720))
        detector = FakeDetector([[(50000, .9)]])
        system = SystemCoordinator(camera, MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(),
                                   AlertAggregator(MagicMock()), audio, MagicMock(), MagicMock(),
                                   currency_service=CurrencyService(detector))
        try:
            self.assertTrue(system.trigger_currency())
            system._on_demand_thread.join(timeout=5)
            spoken = [e.task.text for e in list(audio._queue.queue)]
        finally:
            system.stop()
        self.assertEqual(detector.shapes, [(720, 1280, 3), (720, 1280, 3)])
        self.assertIn("Năm mươi nghìn đồng.", spoken)


if __name__ == "__main__":
    unittest.main()
