"""Cảnh báo HIGH khi đang ở OCR/VQA/đọc tiền (safety.high_alerts_in_on_demand).

Phản biện SSRC 444 (phiếu B): luồng cảnh báo HIGH phải tự động ngắt hoặc chạy song song khi người
dùng đang ở chế độ OCR/VQA. Ở đây: chỉ HIGH trên dữ liệu VALID mới có tiếng, câu cảnh báo ngắt lời
đọc kết quả, đang thu câu hỏi thì dừng thu, dữ liệu cũ/suy giảm không bao giờ tạo cảnh báo và mất
dữ liệu được nói ra. Không cần micro/MPS/`say`: chạy được trên CI.
"""
import os
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import yaml

from src.audio.audio_coordinator import AudioCoordinator
from src.audio.tts_engine import TTSEngine
from src.contracts.audio import AudioPriority, AudioTask
from src.contracts.frame_packet import FramePacket
from src.contracts.risk import DataQuality, Direction, RiskAssessment, RiskLevel
from src.fusion.alert_aggregator import AlertAggregator
from src.runtime.system_coordinator import (
    LISTEN_INTERRUPTED_TEXT, MODE_ANNOUNCEMENTS, MODE_ANNOUNCEMENTS_HIGH_ON, SystemCoordinator)
from src.speech.recorder import RecordingResult

SPEECH = np.full(1600, 0.1, dtype=np.float32)


def assessment(level=RiskLevel.HIGH, quality=DataQuality.VALID, name="người", track_id=1):
    now = time.monotonic()
    return RiskAssessment(track_id, name, Direction.CENTER, level, quality, .9, "ở rất gần",
                          "test", now, now + 1)


def packet(frame_id=1):
    return FramePacket(frame_id, "test", np.zeros((16, 16, 3), dtype=np.uint8), (16, 16),
                       time.monotonic())


class _Base(unittest.TestCase):
    high_on = True   # các lớp cũ: kiểu "speech" (high_alerts_in_on_demand=True)

    def setUp(self):
        patcher = patch("builtins.print")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.engine = MagicMock(spec=TTSEngine)
        self.engine.is_speaking.return_value = False
        self.audio = AudioCoordinator(self.engine)
        self.posted = []
        original_post = self.audio.post_task

        def record_post(task):
            accepted = original_post(task)
            if accepted:
                self.posted.append(task)
            return accepted

        self.audio.post_task = record_post
        self.camera = MagicMock()
        self.camera.get_latest_frame.return_value = packet()
        self.fsm = MagicMock()
        self.fsm.can_trigger_alert.return_value = True
        self.aggregator = AlertAggregator(self.fsm)
        self.ocr, self.vqa = MagicMock(), MagicMock()
        self.ocr.process.return_value = MagicMock(text="Đọc xong", latency_sec=.1, error_message=None)
        self.vqa.answer.return_value = MagicMock(answer="Trả lời xong", latency_sec=.1)

    def build(self, **kwargs):
        self.system = SystemCoordinator(
            self.camera, MagicMock(), MagicMock(), MagicMock(), MagicMock(), self.fsm,
            self.aggregator, self.audio, self.ocr, self.vqa,
            high_alerts_in_on_demand=self.high_on, **kwargs)
        self.addCleanup(self.system.stop)
        return self.system

    def enter(self, mode):
        """Chọn chế độ như khi bấm phím, bỏ qua câu thông báo chế độ (đã đọc xong)."""
        self.system.set_on_demand_active(True, mode)
        self.system._finish_on_demand(self.system._active_on_demand_token)
        self.audio.interrupt()

    def high_texts(self):
        return [t.text for t in self.posted if t.priority == AudioPriority.HIGH_RISK]


class TestHighAlertsInOnDemandModes(_Base):
    def test_high_alert_is_spoken_in_every_on_demand_mode(self):
        self.build()
        for mode in ("OCR", "VQA", "MONEY"):
            with self.subTest(mode=mode):
                self.posted.clear()
                self.aggregator.release_global_interval()
                self.enter(mode)
                snapshot = self.system.get_runtime_snapshot()
                self.assertEqual(snapshot["selected_mode"], mode)
                self.assertTrue(snapshot["safety_alerts_enabled"])
                self.system._post_safety_alert([assessment()], DataQuality.VALID)
                self.assertEqual(self.high_texts(), ["người phía trước"])

    def test_medium_low_and_unreliable_data_stay_silent(self):
        self.build()
        self.enter("OCR")
        self.system._post_safety_alert([assessment(RiskLevel.MEDIUM)], DataQuality.VALID)
        self.system._post_safety_alert([assessment(RiskLevel.LOW)], DataQuality.VALID)
        for quality in (DataQuality.STALE, DataQuality.DEGRADED, DataQuality.UNAVAILABLE):
            self.system._post_safety_alert([assessment(quality=quality)], quality)
        self.system._post_safety_alert([assessment(RiskLevel.UNDETERMINED,
                                                   DataQuality.STALE)], DataQuality.STALE)
        self.assertEqual(self.high_texts(), [])
        self.fsm.mark_alert_triggered.assert_not_called()

    def test_high_alert_interrupts_result_being_read(self):
        self.build()
        self.enter("OCR")
        self.audio.start()
        self.addCleanup(self.audio.stop)
        speaking = threading.Event()
        speaking.set()
        self.engine.is_speaking.side_effect = speaking.is_set
        self.engine.stop.side_effect = lambda: None
        result = AudioTask(priority=AudioPriority.ON_DEMAND, text="Một đoạn chữ rất dài", interruptible=True)
        self.assertTrue(self.audio.post_task(result))
        deadline = time.monotonic() + 2
        while self.audio._current_task is not result and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertIs(self.audio._current_task, result)
        self.system._post_safety_alert([assessment()], DataQuality.VALID)
        self.engine.stop.assert_called()           # lời đọc kết quả bị ngắt
        speaking.clear()
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if any(c.args == ("người phía trước",) for c in self.engine.speak.call_args_list):
                break
            time.sleep(0.01)
        self.engine.speak.assert_any_call("người phía trước")
        self.assertEqual(self.system.get_runtime_snapshot()["selected_mode"], "OCR")

    def test_mode_announcement_no_longer_says_alerts_off(self):
        self.build()
        self.system.set_on_demand_active(True, "OCR")
        self.assertEqual([t.text for t in self.posted], [MODE_ANNOUNCEMENTS_HIGH_ON["OCR"]])
        for text in MODE_ANNOUNCEMENTS_HIGH_ON.values():
            self.assertNotIn("tắt cảnh báo", text)

    def test_mode_announcement_is_not_cut_by_high_alert(self):
        self.build()
        self.system.set_on_demand_active(True, "VQA")
        self.system._post_safety_alert([assessment()], DataQuality.VALID)
        # Câu "Chế độ hỏi đáp" còn chờ phát: cảnh báo chưa được tổng hợp (không tốn cooldown).
        self.assertEqual(self.high_texts(), [])
        self.fsm.mark_alert_triggered.assert_not_called()

    def test_data_loss_is_announced_in_on_demand_mode(self):
        self.build()
        self.enter("OCR")
        with patch.object(self.system, "_diagnose", return_value="depth"):
            self.system._check_health(time.monotonic())
        texts = [t.text for t in self.posted]
        self.assertIn(SystemCoordinator.STATUS_MESSAGES["depth"], texts)
        self.posted.clear()
        with patch.object(self.system, "_diagnose", return_value=None):
            self.system._check_health(time.monotonic())
        self.assertIn(SystemCoordinator.RECOVERED_WARNING, [t.text for t in self.posted])

    def test_c_returns_to_warning_and_alerts_keep_working(self):
        self.build()
        self.enter("MONEY")
        self.system.enter_warning_mode()
        self.audio.interrupt()
        fresh = assessment()
        self.system._post_safety_alert([fresh], DataQuality.VALID)
        self.assertEqual(self.high_texts(), ["người phía trước"])


class TestReadingModesIgnoreHeldObjects(_Base):
    """Đọc chữ/đọc tiền: vật đang cầm sát camera (vật cản chung, điện thoại...) không ngắt lời đọc."""

    def build_reading(self):
        return self.build(reading_mode_ignored_alerts=["vật cản", "điện thoại"])

    def test_held_object_is_ignored_in_ocr_and_money(self):
        self.build_reading()
        for mode in ("OCR", "MONEY"):
            with self.subTest(mode=mode):
                self.posted.clear()
                self.aggregator.release_global_interval()
                self.enter(mode)
                self.system._post_safety_alert([assessment(name="vật cản", track_id=-100),
                                                assessment(name="điện thoại", track_id=2)], DataQuality.VALID)
                self.assertEqual(self.high_texts(), [])

    def test_person_still_alerts_while_reading(self):
        self.build_reading()
        self.enter("OCR")
        self.system._post_safety_alert([assessment(name="vật cản", track_id=-100),
                                        assessment(name="người", track_id=3)], DataQuality.VALID)
        self.assertEqual(self.high_texts(), ["người phía trước"])

    def test_vqa_and_warning_are_not_filtered(self):
        self.build_reading()
        for mode in ("VQA", "WARNING"):
            with self.subTest(mode=mode):
                self.posted.clear()
                self.aggregator.release_global_interval()
                if mode == "WARNING":
                    self.system.enter_warning_mode()
                    self.audio.interrupt()
                else:
                    self.enter(mode)
                self.system._post_safety_alert([assessment(name="vật cản", track_id=-100)], DataQuality.VALID)
                self.assertEqual(self.high_texts(), ["vật cản phía trước"])


class TestHighAlertDuringVoiceQuestion(_Base):
    """Cảnh báo HIGH khi đang thu câu hỏi: dừng thu, không nhận dạng phần đã thu."""

    def test_high_alert_stops_recording_and_question_is_dropped(self):
        started, release = threading.Event(), threading.Event()

        class Recorder:
            endpointer_kwargs = {"max_sec": 8.0}

            def record(self, stop_event):
                started.set()
                stop_event.wait(timeout=5)
                release.set()
                return RecordingResult(SPEECH, "stopped", True)

        transcriber = MagicMock()
        transcriber.transcribe.return_value = "Cái gì đây?"
        self.audio.start()
        self.addCleanup(self.audio.stop)
        self.build(voice_recorder=Recorder(), transcriber=transcriber)
        self.assertTrue(self.system.trigger_vqa(None))
        self.assertTrue(started.wait(timeout=5))
        self.system._post_safety_alert([assessment()], DataQuality.VALID)
        self.assertTrue(release.wait(timeout=2), "cảnh báo HIGH phải dừng thu micro")
        self.system._on_demand_thread.join(timeout=5)
        self.assertFalse(self.system._on_demand_thread.is_alive())
        transcriber.transcribe.assert_not_called()
        self.vqa.answer.assert_not_called()
        texts = [t.text for t in self.posted]
        self.assertIn("người phía trước", texts)
        self.assertIn(LISTEN_INTERRUPTED_TEXT, texts)
        self.assertLess(texts.index("người phía trước"), texts.index(LISTEN_INTERRUPTED_TEXT))

    def test_stale_high_does_not_stop_recording(self):
        stop_seen = []

        class Recorder:
            endpointer_kwargs = {"max_sec": 8.0}

            def __init__(self):
                self.started = threading.Event()
                self.go = threading.Event()

            def record(self, stop_event):
                self.started.set()
                self.go.wait(timeout=5)
                stop_seen.append(stop_event.is_set())
                return RecordingResult(SPEECH, "end_of_speech", True)

        recorder = Recorder()
        transcriber = MagicMock()
        transcriber.transcribe.return_value = "Cái gì đây?"
        self.audio.start()
        self.addCleanup(self.audio.stop)
        self.build(voice_recorder=recorder, transcriber=transcriber)
        self.assertTrue(self.system.trigger_vqa(None))
        self.assertTrue(recorder.started.wait(timeout=5))
        self.system._post_safety_alert([assessment(quality=DataQuality.STALE)], DataQuality.STALE)
        recorder.go.set()
        self.system._on_demand_thread.join(timeout=5)
        self.assertEqual(stop_seen, [False])
        transcriber.transcribe.assert_called_once()
        self.assertNotIn(LISTEN_INTERRUPTED_TEXT, [t.text for t in self.posted])


class TestLegacyMutedBehaviour(_Base):
    """high_alerts_in_on_demand=False: giữ đúng hành vi cũ (tắt cả HIGH tới khi bấm C)."""
    high_on = False

    def test_high_is_muted_and_announcement_says_so(self):
        self.build()
        self.system.set_on_demand_active(True, "OCR")
        self.assertEqual(self.posted[0].text, MODE_ANNOUNCEMENTS["OCR"])
        self.audio.interrupt()
        self.system._post_safety_alert([assessment()], DataQuality.VALID)
        self.assertEqual(self.high_texts(), [])
        self.assertFalse(self.system.get_runtime_snapshot()["safety_alerts_enabled"])
        with patch.object(self.system, "_diagnose", return_value="depth"):
            self.system._check_health(time.monotonic())
        self.assertNotIn(SystemCoordinator.STATUS_MESSAGES["depth"], [t.text for t in self.posted])


class TestAppConfigDefault(unittest.TestCase):
    def test_app_config_keeps_high_alerts_in_on_demand_modes(self):
        path = os.path.join(os.path.dirname(__file__), "..", "configs", "app_config.yaml")
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.assertEqual(cfg["safety"]["on_demand_high_alert"], "earcon")
        self.assertGreater(cfg["safety"]["auto_return_warning_sec"], 0)
        ignored = cfg["safety"]["reading_mode_ignore_classes"]
        self.assertIn("generic", ignored)
        self.assertNotIn("person", ignored)  # người luôn được cảnh báo


if __name__ == "__main__":
    unittest.main()
