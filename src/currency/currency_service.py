"""Nhận diện tiền Việt Nam (phím M) bằng model YOLO11s phát hiện tờ tiền (``banknote_detector``).

Đọc được nhiều tờ cùng lúc: từng mệnh giá kèm tổng số tiền. Đọc sai làm người dùng mất tiền thật,
nên chỉ trả lời khi mọi khung hình có thấy tiền cho cùng một kết quả (cùng số tờ, cùng mệnh giá
từng tờ) và kết quả đó có ở ít nhất 2 khung; khung không thấy tờ nào không được tính. Không chọn
theo đa số, vì một khung thấy thêm hoặc bớt một tờ có thể do tờ bị che. Còn lại nói
"chưa ổn định"/"chưa nhận ra".
Không bao giờ nói tiền thật/giả.
"""
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

from src.currency.banknote_detector import BanknoteDetector, BanknoteModelUnavailable

# Các mệnh giá tiền giấy/polymer đang lưu hành.
DENOMINATIONS: Dict[int, str] = {
    1000: "Một nghìn đồng",
    2000: "Hai nghìn đồng",
    5000: "Năm nghìn đồng",
    10000: "Mười nghìn đồng",
    20000: "Hai mươi nghìn đồng",
    50000: "Năm mươi nghìn đồng",
    100000: "Một trăm nghìn đồng",
    200000: "Hai trăm nghìn đồng",
    500000: "Năm trăm nghìn đồng",
}

UNCLEAR_TEXT = "Chưa nhận ra tờ tiền. Hãy để tờ tiền phẳng, gần camera, đủ sáng rồi bấm M lại."
UNSTABLE_TEXT = "Kết quả chưa ổn định. Hãy giữ yên tiền trước camera rồi bấm M lại."
UNAVAILABLE_TEXT = "Chưa có mô hình nhận diện tiền, không đọc được mệnh giá."

_DIGITS = ("không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín")


def _three_digits(n: int, full: bool) -> List[str]:
    hundreds, tens, ones = n // 100, n // 10 % 10, n % 10
    words = [_DIGITS[hundreds], "trăm"] if hundreds or full else []
    if tens == 0:
        if ones and words:
            words.append("linh")
    elif tens == 1:
        words.append("mười")
    else:
        words += [_DIGITS[tens], "mươi"]
    if ones:
        if ones == 1 and tens >= 2:
            words.append("mốt")
        elif ones == 5 and tens >= 1:
            words.append("lăm")
        else:
            words.append(_DIGITS[ones])
    return words


def number_to_words(n: int) -> str:
    """Đọc số nguyên không âm bằng chữ: 1050000 -> "một triệu không trăm năm mươi nghìn"."""
    if n == 0:
        return "không"
    groups = []
    while n:
        groups.append(n % 1000)
        n //= 1000
    units = ("", "nghìn", "triệu", "tỷ", "nghìn tỷ")
    words: List[str] = []
    for index in range(len(groups) - 1, -1, -1):
        if groups[index]:
            words += _three_digits(groups[index], full=bool(words))
            if units[index]:
                words.append(units[index])
    return " ".join(words)


@dataclass(frozen=True)
class BanknoteReading:
    status: str  # "OK" | "UNCLEAR" | "UNSTABLE" | "UNAVAILABLE"
    denominations: Tuple[int, ...] = ()  # mỗi tờ một phần tử, lớn -> nhỏ

    @property
    def total(self) -> int:
        return sum(self.denominations)

    @property
    def denomination(self) -> Optional[int]:
        """Mệnh giá khi chỉ có đúng một tờ."""
        return self.denominations[0] if self.status == "OK" and len(self.denominations) == 1 else None


def reading_from_detections(detections: Iterable[Tuple[int, float]]) -> BanknoteReading:
    notes = tuple(sorted((value for value, _ in detections if value in DENOMINATIONS), reverse=True))
    return BanknoteReading("OK", notes) if notes else BanknoteReading("UNCLEAR")


def combine_readings(readings: Iterable[BanknoteReading], min_agree: int = 2) -> BanknoteReading:
    """Gộp nhiều khung: khung không thấy tiền không tính; mọi khung thấy tiền phải cho cùng kết quả
    (một khung thấy thêm/bớt một tờ có thể là tờ bị che, nên không chọn theo đa số) và kết quả đó
    xuất hiện ở >= ``min_agree`` khung."""
    readings = list(readings)
    if any(r.status == "UNAVAILABLE" for r in readings):
        return BanknoteReading("UNAVAILABLE")
    seen = Counter(r.denominations for r in readings if r.status == "OK")
    if not seen:
        return BanknoteReading("UNCLEAR")
    if len(seen) == 1:
        notes, count = next(iter(seen.items()))
        if count >= min_agree:
            return BanknoteReading("OK", notes)
    return BanknoteReading("UNSTABLE")


def _conflicting(readings: Iterable[BanknoteReading]) -> bool:
    return len({r.denominations for r in readings if r.status == "OK"}) > 1


def _short_name(value: int) -> str:
    return DENOMINATIONS[value].rsplit(" ", 1)[0].lower()  # "một trăm nghìn"


def spoken_text(reading: BanknoteReading) -> str:
    if reading.status == "UNAVAILABLE":
        return UNAVAILABLE_TEXT
    if reading.status == "UNSTABLE":
        return UNSTABLE_TEXT
    if reading.status != "OK":
        return UNCLEAR_TEXT
    notes = reading.denominations
    if len(notes) == 1:
        return f"{DENOMINATIONS[notes[0]]}."
    counts = sorted(Counter(notes).items(), reverse=True)
    head = number_to_words(len(notes)).capitalize() + " tờ"
    if len(counts) == 1:
        head += f" {_short_name(counts[0][0])}"
    else:
        head += ": " + ", ".join(f"{number_to_words(k)} tờ {_short_name(v)}" for v, k in counts)
    return f"{head}. Tổng cộng {number_to_words(reading.total)} đồng."


@dataclass(frozen=True)
class CurrencyResult:
    text: str
    reading: BanknoteReading
    latency_sec: float
    cancelled: bool = False


class CurrencyService:
    def __init__(self, detector: Optional[BanknoteDetector] = None, min_agree: int = 2):
        self.detector = detector or BanknoteDetector()
        self.min_agree = int(min_agree)

    @staticmethod
    def spoken_texts() -> List[str]:
        """Câu cố định có thể đọc, để TTSEngine dựng sẵn clip (câu nhiều tờ đọc bằng `say`)."""
        return [f"{words}." for words in DENOMINATIONS.values()] + [UNCLEAR_TEXT, UNSTABLE_TEXT,
                                                                     UNAVAILABLE_TEXT]

    def warm_up(self, delay_sec: float = 0.0) -> None:
        warm = getattr(self.detector, "warm_up", None)
        if callable(warm):
            warm(delay_sec)

    def _read(self, image: np.ndarray) -> BanknoteReading:
        try:
            return reading_from_detections(self.detector.detect(image))
        except BanknoteModelUnavailable as exc:
            print(f"[CurrencyService] {exc}")
        except Exception as exc:  # noqa: BLE001 - lỗi suy luận: không đoán
            print(f"[CurrencyService] Nhận diện tiền lỗi: {exc}")
        return BanknoteReading("UNAVAILABLE")

    def recognize(self, image: np.ndarray) -> CurrencyResult:
        """Một ảnh (dùng cho đánh giá trên ảnh tĩnh)."""
        t0 = time.monotonic()
        reading = self._read(image)
        return CurrencyResult(spoken_text(reading), reading, time.monotonic() - t0)

    def recognize_frames(self, next_frame: Callable[[], Optional[np.ndarray]], max_frames: int = 4,
                         budget_sec: float = 2.5, should_stop: Callable[[], bool] = lambda: False,
                         request_id: str = "money") -> CurrencyResult:
        """Đọc nhiều khung liên tiếp rồi gộp. Dừng khi đã có kết quả đủ tin, hết ``max_frames``,
        hết ``budget_sec`` (luôn đọc ít nhất một khung), hết khung mới, model lỗi hoặc bị huỷ."""
        t0 = time.monotonic()
        readings: List[BanknoteReading] = []
        for index in range(max_frames):
            if should_stop():
                return CurrencyResult("", BanknoteReading("UNCLEAR"), time.monotonic() - t0, cancelled=True)
            if index > 0 and time.monotonic() - t0 >= budget_sec:
                break
            image = next_frame()
            if image is None:
                break
            readings.append(self._read(image))
            combined = combine_readings(readings, self.min_agree)
            if combined.status in ("OK", "UNAVAILABLE") or _conflicting(readings):
                break  # đã chắc, model lỗi, hoặc đã mâu thuẫn (đọc thêm cũng không thành OK)
        if should_stop():
            return CurrencyResult("", BanknoteReading("UNCLEAR"), time.monotonic() - t0, cancelled=True)
        combined = combine_readings(readings, self.min_agree)
        return CurrencyResult(spoken_text(combined), combined, time.monotonic() - t0)
