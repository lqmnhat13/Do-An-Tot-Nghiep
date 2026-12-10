"""Test cho các lỗi phát hiện khi kiểm thử nghiệm thu trên dữ liệu thật (2026-11-09).

1. Phím Q dùng câu hỏi gây ảo giác ("Mô tả khung cảnh phía trước").
2. Câu dự phòng VQA nghe như "phía trước trống"; validator loại số kiểu Việt Nam
   (25.000 đồng, 12.05.2027); câu trả lời tiếng Anh; câu khẳng định lối đi trống lọt qua.
3. Mất camera / depth treo không được báo bằng giọng nói; camera thật bị thay bằng dummy.
4. OCR (Apple Vision) có thể treo vô hạn và khoá luôn VQA.
"""
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from src.audio.audio_coordinator import AudioCoordinator
from src.audio.tts_engine import TTSEngine
from src.camera.bounded_buffer import BoundedBuffer
from src.camera.camera_manager import CameraManager
from src.contracts.audio import AudioPriority
from src.contracts.frame_packet import FramePacket
from src.contracts.request import OCRRequest
from src.fusion.alert_aggregator import AlertAggregator
from src.ocr.ocr_service import OCRService
from src.runtime.system_coordinator import SystemCoordinator
from src.ui.app_runner import AppRunner
from src.vqa.backend import MLXVLMBackend
from src.vqa.formatting import format_vqa_answer
from src.vqa.safety import SafetyGuardrail


# ---------------------------------------------------------------- 1. Câu hỏi phím Q
class TestVQAKeyQuestion(unittest.TestCase):
    def test_q_key_asks_the_evaluated_question(self):
        # Q giờ hỏi bằng giọng nói (None); câu đã đánh giá là câu mặc định của coordinator.
        from src.runtime.system_coordinator import DEFAULT_VQA_QUESTION
        self.assertEqual(DEFAULT_VQA_QUESTION, "Phía trước có gì?")
        coordinator = MagicMock()
        coordinator.is_listening.return_value = False
        runner = AppRunner(coordinator, hud_renderer=MagicMock(), enable_gui=True)
        keys = iter([ord('q'), 27])
        with patch("src.ui.app_runner.cv2") as cv2:
            cv2.waitKey.side_effect = lambda _: next(keys)
            runner.run()
        coordinator.trigger_vqa.assert_called_once_with(None)


# ---------------------------------------------------------------- 2. VQA an toàn và tiếng Việt
class TestVQAAnswerHandling(unittest.TestCase):
    def test_vietnamese_numbers_are_not_sentence_breaks(self):
        for text in ("Giá là 25.000 đồng.", "Hộp sữa hết hạn ngày 12.05.2027.",
                     "Khoai tây chiên giá 1.29 đô la.", "Thuốc 2,5 mg mỗi viên."):
            with self.subTest(text=text):
                self.assertEqual(MLXVLMBackend._validated_answer(text, 128), text)

    def test_four_real_sentences_are_still_rejected(self):
        with self.assertRaises(RuntimeError):
            MLXVLMBackend._validated_answer("Có ghế. Có bàn. Có tủ. Có đèn.", 128)

    def test_english_answer_is_rejected(self):
        with self.assertRaises(RuntimeError):
            MLXVLMBackend._validated_answer(
                "Bathroom with a sink, a towel hanging on a rack, and a mirror on the wall.", 128)

    def test_vietnamese_answer_with_brand_name_is_kept(self):
        text = "Đây là chai nước Coca Cola."
        self.assertEqual(MLXVLMBackend._validated_answer(text, 128), text)

    def test_fallback_without_answer_never_suggests_empty_path(self):
        text = format_vqa_answer("", None).lower()
        self.assertNotIn("chưa phát hiện", text)
        self.assertNotIn("không có", text)
        self.assertIn("thử lại", text)

    def test_answers_claiming_clear_path_are_refused(self):
        guard = SafetyGuardrail()
        for answer in ("Lối đi thông thoáng.", "Phía trước trống, không có gì.",
                       "Hành lang phía trước trống trải.", "The path is clear."):
            with self.subTest(answer=answer):
                self.assertIsNotNone(guard.check_answer(answer))

    def test_empty_objects_are_not_path_claims(self):
        guard = SafetyGuardrail()
        for answer in ("Có một chiếc ghế trống bên trái.", "Trên bàn có một chai nước trống."):
            with self.subTest(answer=answer):
                self.assertIsNone(guard.check_answer(answer))


# ---------------------------------------------------------------- 3. Hỏng phải được báo
class _FailingCapture:
    def __init__(self, *args, **kwargs):
        pass

    def isOpened(self):
        return False

    def read(self):
        return False, None

    def set(self, *args):
        pass

    def release(self):
        pass


class TestCameraLossIsNotHidden(unittest.TestCase):
    def test_real_camera_never_falls_back_to_synthetic_frames(self):
        with patch("src.camera.camera_manager.cv2.VideoCapture", _FailingCapture):
            camera = CameraManager(source=0, reconnect_delay_sec=0.01, max_reconnect_attempts=2)
            buffer = BoundedBuffer(2)
            camera.subscribe(buffer)
            camera.start()
            try:
                time.sleep(0.3)
                self.assertFalse(camera._is_dummy)
                self.assertFalse(camera.is_alive())
                self.assertIsNone(buffer.get(timeout=0.05))
            finally:
                camera.stop()


class _FlakyCapture:
    """Webcam giả: đọc lỗi trong ``fail_sec`` giây kể từ lần đọc thứ 5 (như iPhone khựng), rồi tốt lại."""
    opened = 0

    def __init__(self, *args, fail_sec=0.3):
        type(self).opened += 1
        self.reads = 0
        self.fail_from = None
        self.fail_sec = fail_sec

    def isOpened(self):
        return True

    def set(self, *args):
        pass

    def read(self):
        time.sleep(0.005)
        self.reads += 1
        if self.reads == 5:
            self.fail_from = time.monotonic()
        if self.fail_from is not None and time.monotonic() - self.fail_from < self.fail_sec:
            return False, None
        return True, np.zeros((48, 64, 3), np.uint8)

    def release(self):
        pass


class TestTransientCameraReadFailure(unittest.TestCase):
    def run_camera(self, tolerance, fail_sec, watch_sec=0.8):
        _FlakyCapture.opened = 0
        factory = lambda *a: _FlakyCapture(fail_sec=fail_sec)  # noqa: E731
        with patch("src.camera.camera_manager.cv2.VideoCapture", factory):
            camera = CameraManager(source=0, width=64, height=48, reconnect_delay_sec=0.01,
                                   read_fail_tolerance_sec=tolerance)
            camera.start()
            alive_samples = []
            try:
                deadline = time.monotonic() + watch_sec
                while time.monotonic() < deadline:
                    alive_samples.append(camera.is_alive())
                    time.sleep(0.005)
            finally:
                camera.stop()
        return _FlakyCapture.opened, alive_samples

    def test_short_glitch_keeps_connection_and_alive(self):
        opened, alive = self.run_camera(tolerance=1.0, fail_sec=0.3)
        self.assertEqual(opened, 1)                 # không đóng/mở lại camera
        self.assertTrue(all(alive[20:]))            # không bao giờ báo mất trong lúc khựng ngắn

    def test_long_failure_still_reopens(self):
        opened, alive = self.run_camera(tolerance=0.1, fail_sec=5.0)
        self.assertGreaterEqual(opened, 2)          # lỗi kéo dài: đóng và mở lại như cũ
        self.assertIn(False, alive)


class TestHealthAnnouncements(unittest.TestCase):
    def setUp(self):
        self.engine = MagicMock(spec=TTSEngine)
        self.engine.is_speaking.return_value = False
        self.audio = AudioCoordinator(self.engine)
        self.camera = MagicMock()
        self.camera.is_alive.return_value = True
        self.depth = MagicMock()
        self.depth.load_error = None
        self.system = SystemCoordinator(self.camera, MagicMock(), MagicMock(), self.depth,
                                        MagicMock(), MagicMock(), AlertAggregator(MagicMock()),
                                        self.audio, MagicMock(), MagicMock())
        self.t0 = 1000.0
        self.system._started_at = self.t0
        self.posted = []
        original = self.audio.post_task

        def record(task):
            self.posted.append(task)
            return original(task)
        self.audio.post_task = record

    def tearDown(self):
        self.system.stop()

    def fresh_frame(self, now):
        self.camera.get_latest_frame.return_value = FramePacket(
            1, "cam", np.zeros((8, 8, 3), np.uint8), (8, 8), now)

    def healthy_at(self, now):
        self.fresh_frame(now)
        self.system.watchdog._heartbeats = {"detection_worker": now, "depth_worker": now}
        self.system._last_valid_pair_time = now

    def status_texts(self):
        return [t.text for t in self.posted if t.priority == AudioPriority.SYSTEM_STATUS]

    def test_no_announcement_while_healthy(self):
        now = self.t0 + 20
        with patch("src.runtime.watchdog.time.monotonic", return_value=now):
            self.healthy_at(now)
            self.assertIsNone(self.system._check_health(now))
        self.assertEqual(self.status_texts(), [])

    def test_camera_loss_is_spoken_and_repeated(self):
        now = self.t0 + 20
        self.camera.is_alive.return_value = False
        self.fresh_frame(now - 5)
        self.assertEqual(self.system._check_health(now), "camera")
        self.system._check_health(now + 1)          # không lặp ngay
        self.system._check_health(now + 11)         # nhắc lại sau khoảng lặp
        texts = self.status_texts()
        self.assertEqual(len(texts), 2)
        self.assertIn("camera", texts[0].lower())
        self.assertIn("tạm ngừng", texts[0].lower())

    def test_camera_loss_is_spoken_even_in_ocr_mode(self):
        self.system.set_on_demand_active(True, "OCR")
        self.system._finish_on_demand(self.system._active_on_demand_token)
        now = self.t0 + 20
        self.camera.get_latest_frame.return_value = None
        self.system._check_health(now)
        self.assertEqual(len(self.status_texts()), 1)

    def test_stale_depth_is_spoken_in_warning_mode(self):
        now = self.t0 + 20
        with patch("src.runtime.watchdog.time.monotonic", return_value=now):
            self.healthy_at(now)
            self.system._last_valid_pair_time = now - 5
            self.assertEqual(self.system._check_health(now), "depth")
        self.assertIn("độ sâu", self.status_texts()[0].lower())

    def test_stalled_depth_worker_is_spoken(self):
        now = self.t0 + 20
        with patch("src.runtime.watchdog.time.monotonic", return_value=now):
            self.healthy_at(now)
            self.system.watchdog._heartbeats["depth_worker"] = now - 10
            self.assertEqual(self.system._check_health(now), "depth")

    def test_depth_model_load_failure_is_spoken(self):
        now = self.t0 + 20
        self.depth.load_error = "Không nạp được Depth Anything"
        with patch("src.runtime.watchdog.time.monotonic", return_value=now):
            self.healthy_at(now)
            self.assertEqual(self.system._check_health(now), "depth")

    def test_recovery_is_spoken_once(self):
        now = self.t0 + 20
        self.camera.is_alive.return_value = False
        self.camera.get_latest_frame.return_value = None
        self.system._check_health(now)
        self.camera.is_alive.return_value = True
        with patch("src.runtime.watchdog.time.monotonic", return_value=now + 2):
            self.healthy_at(now + 2)
            self.system._check_health(now + 2)
            self.system._check_health(now + 3)
        texts = self.status_texts()
        self.assertEqual(len(texts), 2)
        self.assertIn("trở lại", texts[1])

    def test_no_false_depth_message_right_after_camera_returns(self):
        now = self.t0 + 20
        self.camera.is_alive.return_value = False
        self.camera.get_latest_frame.return_value = None
        self.assertEqual(self.system._check_health(now), "camera")
        # Camera có lại, pipeline chưa kịp ra cặp VALID (heartbeat/VALID cũ từ trước khi mất).
        self.camera.is_alive.return_value = True
        back = now + 1
        with patch("src.runtime.watchdog.time.monotonic", return_value=back + 1):
            self.fresh_frame(back + 1)
            self.system.watchdog._heartbeats = {"detection_worker": now - 5, "depth_worker": now - 5}
            self.system._last_valid_pair_time = now - 5
            self.assertEqual(self.system._check_health(back), "camera")
            self.assertEqual(self.system._check_health(back + 1), "camera")
        self.assertEqual(len(self.status_texts()), 1)  # chỉ câu mất camera, không có "độ sâu"
        # Có cặp VALID mới -> báo phục hồi một lần.
        with patch("src.runtime.watchdog.time.monotonic", return_value=back + 1.5):
            self.healthy_at(back + 1.5)
            self.assertIsNone(self.system._check_health(back + 1.5))
        self.assertIn("trở lại", self.status_texts()[-1])

    def test_pipeline_still_broken_after_camera_returns_is_reported(self):
        now = self.t0 + 20
        self.camera.is_alive.return_value = False
        self.camera.get_latest_frame.return_value = None
        self.system._check_health(now)
        self.camera.is_alive.return_value = True
        late = now + 1 + self.system.watchdog.timeout_sec + 0.1
        with patch("src.runtime.watchdog.time.monotonic", return_value=late):
            self.fresh_frame(late)
            self.system.watchdog._heartbeats = {"detection_worker": late, "depth_worker": late}
            self.system._last_valid_pair_time = now - 5   # không có cặp VALID nào sau khi camera về
            self.assertEqual(self.system._check_health(now + 1), "camera")
            self.assertEqual(self.system._check_health(late), "depth")
        self.assertIn("độ sâu", self.status_texts()[-1].lower())

    def make_system(self, warning_data_timeout_sec):
        system = SystemCoordinator(self.camera, MagicMock(), MagicMock(), self.depth,
                                   MagicMock(), MagicMock(), AlertAggregator(MagicMock()),
                                   self.audio, MagicMock(), MagicMock(),
                                   watchdog_timeout_sec=3.0,
                                   warning_data_timeout_sec=warning_data_timeout_sec)
        system._started_at = self.t0
        self.addCleanup(system.stop)
        return system

    def gap_at(self, system, now, valid_gap, frame_gap=0.0, worker_gap=0.0):
        self.fresh_frame(now - frame_gap)
        system.watchdog._heartbeats = {"detection_worker": now - worker_gap,
                                       "depth_worker": now - worker_gap}
        system._last_valid_pair_time = now - valid_gap

    def test_warning_mode_reports_data_gap_after_short_timeout(self):
        """Chế độ Cảnh báo: cặp VALID dừng 1.6 s là phải báo, không chờ 3 s như trước
        (đo trên iPhone 6 phút: khoảng hở lớn nhất khi khỏe 0.55 s)."""
        system = self.make_system(1.5)
        now = self.t0 + 20
        with patch("src.runtime.watchdog.time.monotonic", return_value=now):
            self.gap_at(system, now, valid_gap=1.6)
            self.assertEqual(system._check_health(now), "depth")

    def test_warning_mode_reports_stalled_worker_after_short_timeout(self):
        system = self.make_system(1.5)
        now = self.t0 + 20
        with patch("src.runtime.watchdog.time.monotonic", return_value=now):
            self.gap_at(system, now, valid_gap=0.0, worker_gap=1.6)
            self.assertEqual(system._check_health(now), "detection")

    def test_warning_mode_names_camera_not_depth_when_frames_stop(self):
        """Camera ngừng ra khung 1.6 s (vẫn is_alive): phải nói "mất camera", không nói nhầm
        "độ sâu gián đoạn" rồi mới đổi câu khi tới CAMERA_TIMEOUT_SEC (2 s)."""
        system = self.make_system(1.5)
        now = self.t0 + 20
        with patch("src.runtime.watchdog.time.monotonic", return_value=now):
            self.gap_at(system, now, valid_gap=1.6, frame_gap=1.6)
            self.assertEqual(system._check_health(now), "camera")
        self.assertEqual(len(self.status_texts()), 1)
        self.assertIn("camera", self.status_texts()[0].lower())

    def test_on_demand_mode_keeps_long_timeout(self):
        """Lần VQA đầu nạp MLX làm pipeline hở 1.93 s (đo app thật): ở OCR/VQA/tiền vẫn dùng
        watchdog_timeout_sec, không báo nhầm và không cắt câu trả lời."""
        system = self.make_system(1.5)
        system.set_on_demand_active(True, "VQA")
        system._finish_on_demand(system._active_on_demand_token)
        now = self.t0 + 20
        with patch("src.runtime.watchdog.time.monotonic", return_value=now):
            self.gap_at(system, now, valid_gap=2.0, worker_gap=2.0)
            self.assertIsNone(system._check_health(now))
            self.gap_at(system, now, valid_gap=3.1)
            self.assertEqual(system._check_health(now), "depth")

    def make_dark_gated_system(self):
        system = SystemCoordinator(self.camera, MagicMock(), MagicMock(), self.depth,
                                   MagicMock(), MagicMock(), AlertAggregator(MagicMock()),
                                   self.audio, MagicMock(), MagicMock(),
                                   warning_data_timeout_sec=1.5, dark_frame_luma=10.0)
        system._started_at = self.t0
        self.addCleanup(system.stop)
        return system

    @staticmethod
    def packet(value, t=0.0):
        return FramePacket(1, "cam", np.full((48, 64, 3), value, np.uint8), (64, 48), t)

    @staticmethod
    def valid_pair():
        from src.fusion.synchronizer import SynchronizedPair
        from src.contracts.risk import DataQuality
        return SynchronizedPair(MagicMock(), MagicMock(), DataQuality.VALID, 0.0, 0.0)

    def test_dark_frame_downgrades_pair_to_degraded(self):
        """Khung gần đen (che ống kính, phòng tối mịt): Depth Anything báo "vật cản gần" giả
        (NYU làm tối tới độ sáng ~3: 12/119 ảnh báo giả, so với 2/119 ảnh gốc). Không được coi là
        VALID: không cảnh báo theo nó, và cũng không coi là an toàn."""
        from src.contracts.risk import DataQuality
        system = self.make_dark_gated_system()
        gated = system._apply_light_gate(self.packet(3), self.valid_pair())
        self.assertEqual(gated.data_quality, DataQuality.DEGRADED)

    def test_normal_indoor_frame_stays_valid(self):
        from src.contracts.risk import DataQuality
        system = self.make_dark_gated_system()
        # Ảnh NYU tối tới độ sáng ~9 vẫn không tăng báo giả; iPhone trong nhà thấp nhất ~54.
        self.assertEqual(system._apply_light_gate(self.packet(12), self.valid_pair()).data_quality,
                         DataQuality.VALID)

    def test_light_gate_off_by_default(self):
        from src.contracts.risk import DataQuality
        self.assertEqual(self.system._apply_light_gate(self.packet(0), self.valid_pair()).data_quality,
                         DataQuality.VALID)

    def test_dark_scene_is_announced_as_too_dark_not_depth_failure(self):
        system = self.make_dark_gated_system()
        now = self.t0 + 20
        system._apply_light_gate(self.packet(3, now), self.valid_pair())
        with patch("src.runtime.watchdog.time.monotonic", return_value=now):
            self.fresh_frame(now)
            system.watchdog._heartbeats = {"detection_worker": now, "depth_worker": now}
            system._last_valid_pair_time = now - 1.6
            self.assertEqual(system._check_health(now), "dark")
        self.assertIn("tối", self.status_texts()[0].lower())
        self.assertIn("tạm ngừng", self.status_texts()[0].lower())

    def test_startup_grace_period(self):
        self.camera.get_latest_frame.return_value = None
        self.assertIsNone(self.system._check_health(self.t0 + 1))
        self.assertEqual(self.status_texts(), [])

    def test_health_thread_runs_and_stops(self):
        self.system.HEALTH_CHECK_INTERVAL_SEC = 0.01
        with patch.object(self.system, "_check_health") as check:
            self.system.start()
            time.sleep(0.15)
            self.system.stop()
            self.assertGreater(check.call_count, 2)
        self.assertFalse(self.system._health_thread.is_alive())


# ---------------------------------------------------------------- 4. OCR không được treo vô hạn
class _HangingVisionClient:
    """Client Vision giả: hết hạn chờ như tiến trình Vision bị treo."""

    def __init__(self, languages, **kwargs):
        self.read_timeout_sec = kwargs.get("read_timeout_sec")
        self.disabled = False

    def readtext(self, image):
        time.sleep(self.read_timeout_sec)
        raise TimeoutError("Vision không phản hồi đúng hạn")


class _FakeEasyOCR:
    def readtext(self, image):
        return [([[0, 0], [100, 0], [100, 30], [0, 30]], "LỐI THOÁT HIỂM", 0.9)]


class _PassQuality:
    def assess(self, image):
        return True, "ok", {}


class TestOCRTimeouts(unittest.TestCase):
    def test_hanging_vision_falls_back_to_easyocr_within_timeout(self):
        image = np.full((300, 700, 3), 255, np.uint8)
        with patch("src.ocr.ocr_service.VisionWorkerClient", _HangingVisionClient), \
             patch("easyocr.Reader", return_value=_FakeEasyOCR()):
            service = OCRService(engine="vision", use_gpu=False, quality_checker=_PassQuality(),
                                 read_timeout_sec=0.2)
            t0 = time.monotonic()
            result = service.process(OCRRequest(request_id="1", image=image))
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertTrue(result.success)
        self.assertIn("LỐI THOÁT HIỂM", result.text)

    def test_hung_on_demand_task_is_reported_and_releases_worker(self):
        engine = MagicMock(spec=TTSEngine)
        engine.is_speaking.return_value = False
        audio = AudioCoordinator(engine)
        audio.wait_until_idle = MagicMock(return_value=True)
        camera = MagicMock()
        camera.get_latest_frame.return_value = FramePacket(
            1, "cam", np.zeros((8, 8, 3), np.uint8), (8, 8), time.monotonic())
        ocr = MagicMock()
        hang = threading.Event()
        ocr.process.side_effect = lambda req: hang.wait(timeout=5)
        system = SystemCoordinator(camera, MagicMock(), MagicMock(), MagicMock(), MagicMock(),
                                   MagicMock(), AlertAggregator(MagicMock()), audio, ocr, MagicMock())
        system.OCR_TIMEOUT_SEC = 0.2
        posted = []
        original = audio.post_task
        audio.post_task = lambda task: posted.append(task.text) or original(task)
        try:
            self.assertTrue(system.trigger_ocr())
            system._on_demand_thread.join(timeout=2)
            self.assertFalse(system._on_demand_thread.is_alive())
            self.assertTrue(any("quá thời gian" in t for t in posted))
            self.assertTrue(system.trigger_vqa())
        finally:
            hang.set()
            system.stop()


if __name__ == "__main__":
    unittest.main()
