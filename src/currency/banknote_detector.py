"""Phát hiện tờ tiền Việt Nam bằng YOLO11s đã huấn luyện riêng (dự án VND_Object_Detection).

Model: 9 lớp theo thứ tự 1000 -> 500000, huấn luyện trên 11.004 ảnh gộp từ 10 dataset Roboflow
(CC BY 4.0). Kiểm thử của dự án đó (1096 ảnh test, ngưỡng 0,5): đúng tổng 97,7 % ảnh, 0 % ảnh nền
bị báo nhầm; yếu với ảnh cháy sáng, nhiễu hạt, nén JPEG nặng.

Nạp lười ở lần dùng đầu (hoặc ``warm_up`` chạy nền lúc khởi động app). Thiếu tệp trọng số hoặc nạp
lỗi -> ``BanknoteModelUnavailable``; dịch vụ tiền sẽ nói "chưa có mô hình", không đoán.
"""
import os
import threading
import time
from typing import List, Optional, Tuple

import numpy as np

# Thứ tự lớp cố định của model (class_id 0..8).
CLASS_VALUES = (1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000)


class BanknoteModelUnavailable(RuntimeError):
    pass


class BanknoteDetector:
    def __init__(self, weights_path: str = "models/weights/vnd_yolo11s.pt", device: str = "mps",
                 confidence_threshold: float = 0.5, iou_threshold: float = 0.45, input_size: int = 640):
        self.weights_path = weights_path
        self.device = device
        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.input_size = int(input_size)
        self._model = None
        self._error: Optional[str] = None
        self._lock = threading.Lock()  # nạp và suy luận tuần tự (warm_up nền với phím M)

    def _load_locked(self):
        if self._model is not None:
            return self._model
        if self._error is not None:
            raise BanknoteModelUnavailable(self._error)
        if not os.path.isfile(self.weights_path):
            self._error = f"Không thấy tệp trọng số nhận diện tiền: {self.weights_path}"
            raise BanknoteModelUnavailable(self._error)
        try:
            from ultralytics import YOLO
            model = YOLO(self.weights_path)
            names = [str(model.names[i]) for i in range(len(model.names))]
        except Exception as exc:  # noqa: BLE001 - mọi lỗi nạp đều là "không dùng được model"
            self._error = f"Nạp model nhận diện tiền lỗi: {exc}"
            raise BanknoteModelUnavailable(self._error) from exc
        if names != [str(v) for v in CLASS_VALUES]:
            self._error = f"Model tiền có lớp không đúng thứ tự 1000..500000: {names}"
            raise BanknoteModelUnavailable(self._error)
        self._model = model
        return model

    def warm_up(self, delay_sec: float = 0.0) -> None:
        """Nạp model và chạy thử một ảnh đen ở nền (lần suy luận đầu trên MPS mất ~2,5 s), sau
        ``delay_sec`` giây. Bấm M trước lúc đó thì model được nạp ngay ở lần bấm."""
        def run():
            time.sleep(delay_sec)
            try:
                self.detect(np.zeros((480, 640, 3), np.uint8))
            except BanknoteModelUnavailable as exc:
                print(f"[BanknoteDetector] {exc}")
        threading.Thread(target=run, name="BanknoteWarmUp", daemon=True).start()

    def detect(self, image_bgr: np.ndarray) -> List[Tuple[int, float]]:
        """Ảnh BGR -> danh sách (mệnh giá, độ tin cậy) của các tờ có độ tin cậy >= ngưỡng."""
        with self._lock:
            model = self._load_locked()
            result = model.predict(image_bgr, conf=self.confidence_threshold, iou=self.iou_threshold,
                                   imgsz=self.input_size, device=self.device, verbose=False)[0]
        boxes = result.boxes
        return [(CLASS_VALUES[int(c)], float(s))
                for c, s in zip(boxes.cls.tolist(), boxes.conf.tolist())]
