import unittest
from unittest.mock import MagicMock

from src.runtime.preload import preload_on_demand_models


class TestPreloadOnDemandModels(unittest.TestCase):
    """Nạp sẵn VQA, PhoWhisper, mô hình tiền lúc khởi động để phím Q/M không phải chờ nạp."""

    def setUp(self):
        self.calls = []
        self.vqa = MagicMock()
        self.vqa.warm_up.side_effect = lambda: self.calls.append("vqa") or True
        self.stt = MagicMock()
        self.stt.warm_up.side_effect = lambda: self.calls.append("stt") or True
        self.money = MagicMock()
        self.money.recognize.side_effect = lambda image: (
            self.calls.append(("money", image.shape)) or MagicMock(reading=MagicMock(status="UNCLEAR")))

    def test_all_models_warmed_in_order(self):
        result = preload_on_demand_models(self.vqa, self.stt, self.money, log=lambda *a: None)
        # Tiền chạy thử cả khung 1280x720 (camera ở capture 720p) lẫn 640x480: YOLO biên dịch lại
        # theo cỡ ảnh, chỉ chạy thử một cỡ thì lần bấm M đầu vẫn chậm thêm ~0,3 s.
        self.assertEqual(self.calls, ["vqa", "stt", ("money", (720, 1280, 3)), ("money", (480, 640, 3))])
        self.assertEqual({k: v[0] for k, v in result.items()},
                         {"vqa": True, "speech": True, "currency": True})

    def test_one_failure_does_not_stop_the_others(self):
        self.vqa.warm_up.side_effect = RuntimeError("metal")
        self.stt.warm_up.side_effect = lambda: self.calls.append("stt") or False
        result = preload_on_demand_models(self.vqa, self.stt, self.money, log=lambda *a: None)
        self.assertEqual(self.calls[:2], ["stt", ("money", (720, 1280, 3))])
        self.assertFalse(result["vqa"][0])
        self.assertFalse(result["speech"][0])
        self.assertTrue(result["currency"][0])

    def test_missing_currency_model_reported_as_not_ready(self):
        self.money.recognize.side_effect = lambda image: MagicMock(
            reading=MagicMock(status="UNAVAILABLE"))
        result = preload_on_demand_models(None, None, self.money, log=lambda *a: None)
        self.assertEqual(list(result), ["currency"])
        self.assertFalse(result["currency"][0])

    def test_disabled_components_are_skipped(self):
        self.assertEqual(preload_on_demand_models(None, None, None, log=lambda *a: None), {})


if __name__ == "__main__":
    unittest.main()
