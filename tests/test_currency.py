"""Nhận diện tiền Việt Nam bằng YOLO (phím M): đọc nhiều tờ + tổng, không đoán khi chưa chắc."""
import threading
import time
import unittest
from unittest.mock import MagicMock

import numpy as np

from src.audio.audio_coordinator import AudioCoordinator
from src.audio.tts_engine import TTSEngine
from src.contracts.frame_packet import FramePacket
from src.currency.banknote_detector import BanknoteDetector, BanknoteModelUnavailable
from src.currency.currency_service import (
    UNAVAILABLE_TEXT, UNCLEAR_TEXT, UNSTABLE_TEXT, BanknoteReading, CurrencyService, number_to_words,
    reading_from_detections, spoken_text)
from src.fusion.alert_aggregator import AlertAggregator
from src.runtime.system_coordinator import MODE_ANNOUNCEMENTS, SystemCoordinator
from src.vqa.safety import SafetyGuardrail


class FakeDetector:
    """Trả lần lượt danh sách (mệnh giá, tin cậy) cho mỗi khung; phần tử là Exception thì ném ra."""

    def __init__(self, outputs, gate=None, entered=None):
        self.outputs = list(outputs)
        self.calls = 0
        self.gate, self.entered = gate, entered

    def detect(self, image):
        if self.entered is not None:
            self.entered.set()
        if self.gate is not None:
            self.gate.wait(timeout=5)
        item = self.outputs[min(self.calls, len(self.outputs) - 1)]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        return item


class TestNumberToWords(unittest.TestCase):
    def test_readings(self):
        cases = {0: "không", 5000: "năm nghìn", 15000: "mười lăm nghìn", 21000: "hai mươi mốt nghìn",
                 105000: "một trăm linh năm nghìn", 150000: "một trăm năm mươi nghìn",
                 1000000: "một triệu", 1050000: "một triệu không trăm năm mươi nghìn",
                 1205000: "một triệu hai trăm linh năm nghìn", 2: "hai", 3: "ba"}
        for n, words in cases.items():
            with self.subTest(n=n):
                self.assertEqual(number_to_words(n), words)


class TestReadings(unittest.TestCase):
    def test_from_detections_sorted_and_empty(self):
        r = reading_from_detections([(50000, .9), (100000, .8), (50000, .7)])
        self.assertEqual((r.status, r.denominations, r.total), ("OK", (100000, 50000, 50000), 200000))
        self.assertIsNone(r.denomination)  # nhiều tờ
        self.assertEqual(reading_from_detections([]).status, "UNCLEAR")

    def test_spoken_text(self):
        self.assertEqual(spoken_text(BanknoteReading("OK", (100000,))), "Một trăm nghìn đồng.")
        self.assertEqual(spoken_text(BanknoteReading("OK", (100000, 100000))),
                         "Hai tờ một trăm nghìn. Tổng cộng hai trăm nghìn đồng.")
        self.assertEqual(spoken_text(BanknoteReading("OK", (100000, 100000, 50000))),
                         "Ba tờ: hai tờ một trăm nghìn, một tờ năm mươi nghìn. "
                         "Tổng cộng hai trăm năm mươi nghìn đồng.")
        self.assertEqual(spoken_text(BanknoteReading("UNCLEAR")), UNCLEAR_TEXT)
        self.assertEqual(spoken_text(BanknoteReading("UNSTABLE")), UNSTABLE_TEXT)
        self.assertEqual(spoken_text(BanknoteReading("UNAVAILABLE")), UNAVAILABLE_TEXT)
        self.assertNotIn("100", " ".join(CurrencyService.spoken_texts()))  # đọc bằng chữ, dựng sẵn clip


class TestCurrencyService(unittest.TestCase):
    def test_single_image_and_model_failures(self):
        service = CurrencyService(FakeDetector([[(200000, .9)]]))
        result = service.recognize(np.zeros((8, 8, 3), np.uint8))
        self.assertEqual(result.text, "Hai trăm nghìn đồng.")
        self.assertEqual(result.reading.denomination, 200000)
        # Thiếu model / suy luận lỗi: không đoán, báo chưa có mô hình.
        for exc in (BanknoteModelUnavailable("thiếu tệp"), RuntimeError("MPS lỗi")):
            service = CurrencyService(FakeDetector([exc]))
            self.assertEqual(service.recognize(np.zeros((8, 8, 3), np.uint8)).text, UNAVAILABLE_TEXT)

    def test_missing_weights_file_is_unavailable(self):
        service = CurrencyService(BanknoteDetector(weights_path="khong_co/vnd.pt"))
        self.assertEqual(service.recognize(np.zeros((8, 8, 3), np.uint8)).reading.status, "UNAVAILABLE")


class TestMoneyMode(unittest.TestCase):
    def setUp(self):
        self.engine = MagicMock(spec=TTSEngine)
        self.engine.is_speaking.return_value = False
        self.audio = AudioCoordinator(self.engine)
        self.audio.wait_until_idle = MagicMock(return_value=True)
        self.release = threading.Event()
        self.entered = threading.Event()
        detector = FakeDetector([[(50000, .9)]], gate=self.release, entered=self.entered)
        camera = MagicMock()
        camera.get_latest_frame.side_effect = lambda: FramePacket(
            1, "t", np.zeros((8, 8, 3), np.uint8), (8, 8), time.monotonic())
        self.system = SystemCoordinator(camera, MagicMock(), MagicMock(), MagicMock(), MagicMock(),
                                        MagicMock(), AlertAggregator(MagicMock()), self.audio,
                                        MagicMock(), MagicMock(),
                                        currency_service=CurrencyService(detector))

    def tearDown(self):
        self.release.set()
        self.system.stop()

    def texts(self):
        return [e.task.text for e in list(self.audio._queue.queue)]

    def test_money_key_reads_denomination_with_alerts_muted(self):
        self.assertTrue(self.system.trigger_currency())
        self.assertTrue(self.entered.wait(timeout=2))
        snapshot = self.system.get_runtime_snapshot()
        self.assertEqual(snapshot["selected_mode"], "MONEY")
        self.assertFalse(snapshot["safety_alerts_enabled"])
        self.release.set()
        self.system._on_demand_thread.join(timeout=2)
        texts = self.texts()
        self.assertEqual(texts[0], MODE_ANNOUNCEMENTS["MONEY"])
        self.assertIn("Năm mươi nghìn đồng.", texts)
        # Kết thúc tác vụ vẫn giữ chế độ tiền; C mới bật lại cảnh báo.
        self.assertEqual(self.system.get_runtime_snapshot()["selected_mode"], "MONEY")

    def test_c_cancels_money_read(self):
        self.assertTrue(self.system.trigger_currency())
        self.assertTrue(self.entered.wait(timeout=2))
        self.system.enter_warning_mode()
        self.release.set()
        self.system._on_demand_thread.join(timeout=2)
        self.assertNotIn("Năm mươi nghìn đồng.", self.texts())

    def test_set_on_demand_active_accepts_money(self):
        self.system.set_on_demand_active(True, "MONEY")
        self.assertEqual(self.system.get_runtime_snapshot()["selected_mode"], "MONEY")


class TestMoneyGuardrail(unittest.TestCase):
    def test_money_questions_redirected_to_money_key(self):
        guard = SafetyGuardrail()
        for q in ("Tờ tiền này bao nhiêu?", "Đây là tờ tiền mệnh giá bao nhiêu?",
                  "Tờ này có phải tiền giả không?", "Tiền này thật hay giả?", "Mệnh giá là bao nhiêu?"):
            with self.subTest(q=q):
                self.assertEqual(guard.check(q), SafetyGuardrail.MONEY_REDIRECT)
        for q in ("Hóa đơn tiền điện bao nhiêu?", "Món này bao nhiêu tiền?", "Phía trước có gì?"):
            with self.subTest(q=q):
                self.assertIsNone(guard.check(q))


if __name__ == "__main__":
    unittest.main()
