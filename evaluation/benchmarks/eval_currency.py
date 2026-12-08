#!/usr/bin/env python3
"""Đánh giá nhận diện mệnh giá tiền (YOLO11s phát hiện tờ tiền, phím M) trên ảnh có nhãn.

Nhãn lấy từ tiền tố tên tệp: `100000_mat_truoc.jpg` (mệnh giá) hoặc `none_tui_xach.jpg` (không có
tờ tiền). Mỗi ảnh một tờ. Chỉ số quan trọng nhất là `wrong` (đọc ra sai mệnh giá hoặc thừa tờ):
phải bằng 0; trả lời "chưa nhận ra" (`unclear`) thì chấp nhận được. Đây là kết quả một khung; app
còn đòi 2 khung giống nhau nên trên camera thật còn chặt hơn.

Chạy: python evaluation/benchmarks/eval_currency.py --images thu_muc_anh --size 1280x720 --out kq.json
"""
import argparse
import glob
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import cv2

from src.currency.banknote_detector import BanknoteDetector
from src.currency.currency_service import DENOMINATIONS, CurrencyService


def label_of(path: str):
    prefix = os.path.basename(path).split("_")[0].lower()
    return int(prefix) if prefix.isdigit() and int(prefix) in DENOMINATIONS else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images", required=True, help="Thư mục ảnh có nhãn ở tiền tố tên tệp")
    parser.add_argument("--size", default="1280x720",
                        help="Đổi kích thước như khung phím M của app (1280x720); 'gốc' để giữ nguyên")
    parser.add_argument("--weights", default="models/weights/vnd_yolo11s.pt")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    service = CurrencyService(BanknoteDetector(args.weights, device=args.device, confidence_threshold=args.conf))
    rows, counts = [], {"correct": 0, "unclear": 0, "wrong": 0, "false_alarm": 0, "correct_none": 0}
    for path in sorted(glob.glob(os.path.join(args.images, "*"))):
        image = cv2.imread(path)
        if image is None:
            continue
        if args.size != "gốc":
            w, h = (int(v) for v in args.size.lower().split("x"))
            image = cv2.resize(image, (w, h))
        label = label_of(path)
        result = service.recognize(image)
        got = list(result.reading.denominations)
        if label is None:
            outcome = "false_alarm" if got else "correct_none"
        elif not got:
            outcome = "unclear"
        else:
            outcome = "correct" if got == [label] else "wrong"
        counts[outcome] += 1
        rows.append({"file": os.path.basename(path), "label": label, "got": got,
                     "status": result.reading.status, "spoken": result.text,
                     "outcome": outcome, "latency_sec": round(result.latency_sec, 3)})
        print(f"{outcome:13s} {os.path.basename(path)}: nhãn={label} đọc={got} ({result.reading.status})")
    print("Tổng:", counts)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"size": args.size, "weights": args.weights, "conf": args.conf, "counts": counts, "rows": rows},
                      f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
