"""Phương án A+B cho cảnh báo khi người dùng chọn OCR/VQA/đọc tiền.

B: on_demand_high_alert="earcon" - lời cảnh báo tạm tắt (kết quả đọc không bị ngắt), vật nguy cơ cao
   vẫn có tiếng bíp kép phát SONG SONG. A: đọc xong và loa im auto_return_warning_sec giây thì tự về
   chế độ Cảnh báo, nói "Đã bật lại cảnh báo"; C vẫn về ngay. Không cần loa/micro: chạy được trên CI.
"""
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from src.audio.audio_coordinator import AudioCoordinator
from src.audio.tts_engine import TTSEngine, _ClipOutput
from src.contracts.audio import AudioPriority, AudioTask
from src.contracts.frame_packet import FramePacket
from src.contracts.risk import DataQuality, Direction, RiskAssessment, RiskLevel
from src.fusion.alert_aggregator import AlertAggregator
from src.runtime.system_coordinator import (
    AUTO_RETURN_TEXT, HIGH_EARCON_FILE, MODE_ANNOUNCEMENTS_EARCON, SystemCoordinator)
from src.speech.recorder import RecordingResult


def assessment(level=RiskLevel.HIGH, quality=DataQuality.VALID, name="người", track_id=1):
    now = time.monotonic()
    return RiskAssessment(track_id, name, Direction.CENTER, level, quality, .9, "ở rất gần", "test", now, now + 1)


class _Base(unittest.TestCase):
    def setUp(self):
        patcher = patch("builtins.print")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.engine = MagicMock(spec=TTSEngine)
        self.engine.is_speaking.return_value = False
        self.engine.play_earcon.return_value = True
        self.audio = AudioCoordinator(self.engine)
        self.posted = []
        original_post = self.audio.post_task

        def record_post(task):
            ok = original_post(task)
            if ok:
                self.posted.append(task)
            return ok
        self.audio.post_task = record_post
        self.camera = MagicMock()
        self.camera.get_latest_frame.return_value = FramePacket(
            1, "t", np.zeros((16, 16, 3), np.uint8), (16, 16), time.monotonic())
        self.fsm = MagicMock()
        self.fsm.can_trigger_alert.return_value = True
        self.aggregator = AlertAggregator(self.fsm)
        self.ocr, self.vqa = MagicMock(), MagicMock()
        self.ocr.process.return_value = MagicMock(text="Đọc xong", latency_sec=.1, error_message=None)
        self.vqa.answer.return_value = MagicMock(answer="Trả lời xong", latency_sec=.1)

    def build(self, **kwargs):
        kwargs.setdefault("on_demand_high_alert", "earcon")
        self.system = SystemCoordinator(self.camera, MagicMock(), MagicMock(), MagicMock(), MagicMock(),
                                        self.fsm, self.aggregator, self.audio, self.ocr, self.vqa, **kwargs)
        self.addCleanup(self.system.stop)
        return self.system

    def enter(self, mode):
        self.system.set_on_demand_active(True, mode)
        self.system._finish_on_demand(self.system._active_on_demand_token)
        self.audio.interrupt()

    def earcons(self):
        return [c.args[0] for c in self.engine.play_earcon.call_args_list]

    def spoken_high(self):
        return [t.text for t in self.posted if t.priority == AudioPriority.HIGH_RISK]


class TestEarconInOnDemandModes(_Base):
    def setUp(self):
        super().setUp()
        self.audio.start()
        self.addCleanup(self.audio.stop)

    def test_high_plays_earcon_not_speech_in_every_mode(self):
        self.build()
        for mode in ("OCR", "VQA", "MONEY"):
            with self.subTest(mode=mode):
                self.engine.play_earcon.reset_mock()
                self.posted.clear()
                self.aggregator.release_global_interval()
                self.enter(mode)
                snap = self.system.get_runtime_snapshot()
                self.assertEqual(snap["safety_alert_style"], "earcon")
                self.assertTrue(snap["safety_alerts_enabled"])
                self.system._post_safety_alert([assessment()], DataQuality.VALID)
                self.assertEqual(self.earcons(), [HIGH_EARCON_FILE])
                self.assertEqual(self.spoken_high(), [])

    def test_announcement_says_beep(self):
        self.build()
        self.system.set_on_demand_active(True, "OCR")
        self.assertEqual(self.posted[0].text, MODE_ANNOUNCEMENTS_EARCON["OCR"])
        self.assertIn("bíp", self.posted[0].text)

    def test_earcon_does_not_interrupt_result_being_read(self):
        self.build()
        self.enter("OCR")
        speaking = threading.Event()
        speaking.set()
        self.engine.is_speaking.side_effect = speaking.is_set
        result = AudioTask(priority=AudioPriority.ON_DEMAND, text="Đoạn chữ dài", interruptible=True)
        self.assertTrue(self.audio.post_task(result))
        deadline = time.monotonic() + 2
        while self.audio._current_task is not result and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertIs(self.audio._current_task, result)
        self.engine.stop.reset_mock()
        self.system._post_safety_alert([assessment()], DataQuality.VALID)
        self.assertEqual(self.earcons(), [HIGH_EARCON_FILE])
        self.engine.stop.assert_not_called()
        self.assertIs(self.audio._current_task, result)   # câu kết quả vẫn đang đọc
        speaking.clear()

    def test_medium_low_and_unreliable_data_never_beep(self):
        self.build()
        self.enter("VQA")
        self.system._post_safety_alert([assessment(RiskLevel.MEDIUM)], DataQuality.VALID)
        self.system._post_safety_alert([assessment(RiskLevel.LOW)], DataQuality.VALID)
        for q in (DataQuality.STALE, DataQuality.DEGRADED, DataQuality.UNAVAILABLE):
            self.system._post_safety_alert([assessment(quality=q)], q)
        self.engine.play_earcon.assert_not_called()

    def test_cooldown_limits_beep_rate(self):
        # Cùng khoảng nghỉ toàn cục 3,5 s như configs/fusion_rules.yaml (mặc định của lớp là 0).
        self.aggregator = AlertAggregator(self.fsm, global_alert_interval_sec=3.5)
        self.build()
        self.enter("OCR")
        for _ in range(5):
            self.system._post_safety_alert([assessment()], DataQuality.VALID)
        self.assertEqual(len(self.earcons()), 1)

    def test_held_reading_object_does_not_beep(self):
        self.build(reading_mode_ignored_alerts=["vật cản"])
        self.enter("OCR")
        self.system._post_safety_alert([assessment(name="vật cản", track_id=-100)], DataQuality.VALID)
        self.engine.play_earcon.assert_not_called()

    def test_data_loss_still_spoken(self):
        self.build()
        self.enter("OCR")
        with patch.object(self.system, "_diagnose", return_value="depth"):
            self.system._check_health(time.monotonic())
        self.assertIn(SystemCoordinator.STATUS_MESSAGES["depth"], [t.text for t in self.posted])

    def test_warning_mode_still_speaks(self):
        self.build()
        self.enter("OCR")
        self.system.enter_warning_mode()
        self.audio.interrupt()
        self.system._post_safety_alert([assessment()], DataQuality.VALID)
        self.assertEqual(self.spoken_high(), ["người phía trước"])
        self.engine.play_earcon.assert_not_called()

    def test_beep_does_not_stop_voice_question(self):
        started, release = threading.Event(), threading.Event()

        class Recorder:
            endpointer_kwargs = {"max_sec": 8.0}

            def record(self, stop_event):
                started.set()
                release.wait(timeout=5)
                return RecordingResult(np.full(1600, .1, np.float32), "end_of_speech", True)

        transcriber = MagicMock()
        transcriber.transcribe.return_value = "Cái gì đây?"
        self.build(voice_recorder=Recorder(), transcriber=transcriber)
        self.assertTrue(self.system.trigger_vqa(None))
        self.assertTrue(started.wait(timeout=5))
        self.system._post_safety_alert([assessment()], DataQuality.VALID)
        self.assertFalse(self.system._listen_stop_event.is_set())
        release.set()
        self.system._on_demand_thread.join(timeout=5)
        transcriber.transcribe.assert_called_once()
        self.vqa.answer.assert_called_once()


class TestAutoReturnToWarning(_Base):
    def test_returns_after_idle_and_reenables_spoken_alerts(self):
        self.build(auto_return_warning_sec=8)
        self.enter("OCR")
        t = 1000.0
        self.assertFalse(self.system._check_auto_return(t))
        self.assertFalse(self.system._check_auto_return(t + 7.9))
        self.assertTrue(self.system._check_auto_return(t + 8.0))
        snap = self.system.get_runtime_snapshot()
        self.assertEqual(snap["selected_mode"], "WARNING")
        self.assertEqual(snap["safety_alert_style"], "speech")
        self.assertEqual(self.posted[-1].text, AUTO_RETURN_TEXT)
        self.audio.interrupt()
        self.system._post_safety_alert([assessment()], DataQuality.VALID)
        self.assertEqual(self.spoken_high(), ["người phía trước"])

    def test_not_while_task_running_listening_or_speaking(self):
        self.build(auto_return_warning_sec=8)
        self.system.set_on_demand_active(True, "VQA")       # tác vụ đang chạy
        self.audio.interrupt()
        self.assertFalse(self.system._check_auto_return(0.0))
        self.assertFalse(self.system._check_auto_return(100.0))
        self.system._finish_on_demand(self.system._active_on_demand_token)
        with self.system._state_lock:
            self.system._listening = True
        self.assertFalse(self.system._check_auto_return(200.0))
        self.assertFalse(self.system._check_auto_return(300.0))
        with self.system._state_lock:
            self.system._listening = False
        self.engine.is_speaking.return_value = True             # loa còn đọc kết quả
        self.assertFalse(self.system._check_auto_return(400.0))
        self.assertFalse(self.system._check_auto_return(500.0))
        self.engine.is_speaking.return_value = False
        self.assertFalse(self.system._check_auto_return(600.0))  # bắt đầu đếm từ lúc loa im
        self.assertTrue(self.system._check_auto_return(608.0))

    def test_speech_resets_the_countdown(self):
        self.build(auto_return_warning_sec=8)
        self.enter("MONEY")
        self.assertFalse(self.system._check_auto_return(0.0))
        self.engine.is_speaking.return_value = True
        self.assertFalse(self.system._check_auto_return(5.0))
        self.engine.is_speaking.return_value = False
        self.assertFalse(self.system._check_auto_return(6.0))
        self.assertFalse(self.system._check_auto_return(13.0))
        self.assertTrue(self.system._check_auto_return(14.0))

    def test_disabled_when_zero_and_never_in_warning(self):
        self.build(auto_return_warning_sec=0)
        self.enter("OCR")
        self.assertFalse(self.system._check_auto_return(0.0))
        self.assertFalse(self.system._check_auto_return(1e6))
        self.assertEqual(self.system.get_runtime_snapshot()["selected_mode"], "OCR")
        self.system.enter_warning_mode()
        self.system.auto_return_warning_sec = 8
        self.assertFalse(self.system._check_auto_return(0.0))
        self.assertFalse(self.system._check_auto_return(100.0))

    def test_c_still_returns_immediately(self):
        self.build(auto_return_warning_sec=8)
        self.enter("VQA")
        self.system.enter_warning_mode()
        self.assertEqual(self.system.get_runtime_snapshot()["selected_mode"], "WARNING")


class TestEarconMixing(unittest.TestCase):
    def make_output(self):
        out = _ClipOutput(rate=100)
        out._ensure_stream = lambda: None
        return out

    def test_overlay_mixes_without_touching_main_clip_state(self):
        out = self.make_output()
        out.play(np.full(10, 1000, np.int16))
        out.play_overlay(np.full(4, 500, np.int16))
        buf = np.zeros((6, 1), np.int16)
        out._callback(buf, 6, None, None)
        self.assertEqual(buf[:4, 0].tolist(), [1500] * 4)
        self.assertEqual(buf[4:, 0].tolist(), [1000] * 2)
        self.assertTrue(out.is_active())          # câu chính chưa xong
        self.assertIsNone(out._overlay)           # âm báo đã phát hết

    def test_overlay_alone_does_not_count_as_speaking_and_clips(self):
        out = self.make_output()
        out.play_overlay(np.full(3, 30000, np.int16))
        out._data = np.full(3, 30000, np.int16)
        buf = np.zeros((3, 1), np.int16)
        out._callback(buf, 3, None, None)
        self.assertEqual(buf[:, 0].tolist(), [32767] * 3)
        out2 = self.make_output()
        out2.play_overlay(np.full(3, 100, np.int16))
        self.assertFalse(out2.is_active())

    def test_audio_coordinator_play_earcon_requires_running(self):
        engine = MagicMock(spec=TTSEngine)
        engine.play_earcon.return_value = True
        audio = AudioCoordinator(engine)
        self.assertFalse(audio.play_earcon("x.wav"))
        audio.start()
        try:
            self.assertTrue(audio.play_earcon("x.wav"))
            engine.play_earcon.assert_called_once_with("x.wav")
        finally:
            audio.stop()


class TestConstructorValidation(unittest.TestCase):
    def test_rejects_unknown_style(self):
        with self.assertRaises(ValueError):
            SystemCoordinator(MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(),
                              MagicMock(), MagicMock(), MagicMock(), MagicMock(), on_demand_high_alert="loud")


if __name__ == "__main__":
    unittest.main()
