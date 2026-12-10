"""Nạp sẵn các mô hình dùng theo yêu cầu (phím Q, M) lúc khởi động app.

Đo 2026-12-10 trên M1: nạp ở lần bấm đầu làm câu hỏi giọng nói (Q) chậm thêm ~8 s (PhoWhisper
~3,9 s + VQA MLX ~4,3 s) và đọc tiền (M) chậm thêm ~2 s; riêng nạp VQA chiếm GPU làm khâu cảnh
báo vật cản mù 0,8-3,6 s. Gọi TUẦN TỰ ở luồng chính sau khi các model khác đã nạp, trước khi báo
"sẵn sàng": import mlx_vlm/transformers ở luồng khác song song với nạp Depth Anything làm nạp
độ sâu hỏng ("cannot import name 'AutoImageProcessor'").
"""
import time
from typing import Callable, Dict, Optional, Tuple

import numpy as np


def preload_on_demand_models(vqa_service=None, transcriber=None, currency_service=None,
                             log: Callable[..., None] = print) -> Dict[str, Tuple[bool, float]]:
    """Nạp lần lượt VQA, PhoWhisper, mô hình tiền; bỏ qua thành phần None.

    Không bao giờ ném lỗi: nạp hỏng thì lần bấm phím đầu sẽ thử lại hoặc báo lỗi như cũ.
    Trả {tên: (sẵn sàng, số giây)}.
    """
    steps = []
    if vqa_service is not None:
        steps.append(("vqa", vqa_service.warm_up))
    if transcriber is not None:
        steps.append(("speech", transcriber.warm_up))
    if currency_service is not None:
        def warm_currency() -> bool:
            # Cả khung 1280x720 (camera capture 720p) lẫn 640x480: YOLO biên dịch lại theo cỡ ảnh,
            # chỉ chạy thử một cỡ thì lần bấm M đầu vẫn chậm thêm ~0,3 s.
            return all([currency_service.recognize(np.zeros(shape, np.uint8)).reading.status
                        != "UNAVAILABLE" for shape in ((720, 1280, 3), (480, 640, 3))])
        steps.append(("currency", warm_currency))
    result: Dict[str, Tuple[bool, float]] = {}
    for name, warm in steps:
        started = time.monotonic()
        try:
            ok = bool(warm())
        except Exception as exc:  # noqa: BLE001 - nạp sẵn hỏng không được làm app dừng
            log(f"[Preload] {name}: lỗi {exc}")
            ok = False
        result[name] = (ok, time.monotonic() - started)
        log(f"[Preload] {name}: {'sẵn sàng' if ok else 'không nạp được'} sau {result[name][1]:.1f} s")
    return result
