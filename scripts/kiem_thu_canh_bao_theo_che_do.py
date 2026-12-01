#!/usr/bin/env python3
"""Kiểm thử app.py THẬT (YOLO, độ sâu, FSM, hàng đợi âm thanh) cho cảnh báo khi chọn đọc chữ.

Kịch bản: video tổng hợp "người tiến lại gần" (ảnh bus.jpg của ultralytics phóng to dần rồi giữ
nguyên), app chạy --no-gui; giây thứ 3 bấm Space (OCR). Giọng đọc và âm báo được GHI LẠI thay vì phát
ra loa, kèm thời điểm. Kiểm tra phương án A+B (safety.on_demand_high_alert: earcon):
  - câu thông báo chế độ đọc trọn, không bị cắt;
  - vật nguy cơ cao trong lúc OCR -> tiếng bíp, câu kết quả KHÔNG bị dừng;
  - đọc xong, loa im auto_return_warning_sec giây -> "Đã bật lại cảnh báo", về chế độ Cảnh báo,
    sau đó cảnh báo bằng lời trở lại.

Chạy: python scripts/kiem_thu_canh_bao_theo_che_do.py --out evaluation/results/real_data/<ngày>/kiem_thu_ocr_bip.json
Không cần camera/loa/micro; cần model đã tải (YOLO, Depth Anything).
"""
import argparse
import json
import os
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)


def make_video(path, seconds=32):
    import cv2
    import numpy as np
    import ultralytics
    img = cv2.imread(os.path.join(os.path.dirname(ultralytics.__file__), "assets", "bus.jpg"))
    h, w = img.shape[:2]
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
    cx, cy = int(w * 0.18), int(h * 0.62)   # người bên trái ảnh
    for i in range(30 * seconds):
        z = 1.0 + 2.2 * min(1.0, i / (30 * 8))
        cw, ch = int(w / z), int(w / z * 0.75)
        x0 = int(np.clip(cx - cw / 2, 0, w - cw))
        y0 = int(np.clip(cy - ch / 2, 0, h - ch))
        out.write(cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (640, 480)))
    out.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bam-luc", type=float, default=3.0, help="Bấm Space sau chừng này giây kể từ khi app sẵn sàng")
    ap.add_argument("--thoi-luong", type=float, default=28.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    video = os.path.join(tempfile.mkdtemp(prefix="kiem_thu_"), "nguoi_lai_gan.mp4")
    make_video(video)

    from src.audio import tts_engine
    t0 = time.monotonic()
    log, until = [], [0.0]

    def rec(kind, text=""):
        log.append({"t": round(time.monotonic() - t0, 2), "loai": kind, "noi_dung": text})

    def speak(self, text):
        rec("NÓI", text)
        until[0] = time.monotonic() + min(4.0, 0.06 * len(text))   # ~ thời lượng giọng Linh
        return True

    def stop(self):
        if time.monotonic() < until[0]:
            rec("DỪNG LỜI ĐANG ĐỌC")
        until[0] = 0.0

    tts_engine.TTSEngine.speak = speak
    tts_engine.TTSEngine.play_sound = lambda self, f: True
    tts_engine.TTSEngine.stop = stop
    tts_engine.TTSEngine.is_speaking = lambda self: time.monotonic() < until[0]
    tts_engine.TTSEngine.wait_until_done = lambda self, timeout=None: True
    tts_engine.TTSEngine.prerender = lambda self, texts: None
    tts_engine.TTSEngine.play_earcon = lambda self, f: (rec("BÍP", os.path.basename(f)), True)[1]

    from src.runtime import system_coordinator as sc
    holder = {}
    orig = sc.SystemCoordinator.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        holder["c"] = self
    sc.SystemCoordinator.__init__ = init

    modes = []

    def driver():
        while "c" not in holder:
            time.sleep(0.05)
        c = holder["c"]
        time.sleep(args.bam_luc)
        rec("PHÍM", f"Space -> {c.trigger_ocr()}")
        last = None
        while time.monotonic() - t0 < args.thoi_luong + 10:
            s = c.get_runtime_snapshot()
            state = (s["selected_mode"], s.get("safety_alert_style"))
            if state != last:
                rec("CHẾ ĐỘ", f"{state[0]} (cảnh báo: {state[1]})")
                modes.append(state)
                last = state
            time.sleep(0.25)

    threading.Thread(target=driver, daemon=True).start()
    sys.argv = ["app.py", "--source", video, "--no-gui", "--duration", str(args.thoi_luong)]
    import runpy
    runpy.run_path(os.path.join(ROOT, "app.py"), run_name="__main__")

    c = holder["c"]

    def first(kind, contains=""):
        return next((e for e in log if e["loai"] == kind and contains in e["noi_dung"]), None)

    press = first("PHÍM")
    result = first("NÓI", "chữ trong ảnh") or next(
        (e for e in log if e["loai"] == "NÓI" and press and e["t"] > press["t"] + 1.5
         and "Chế độ" not in e["noi_dung"] and "Đang xử lý" not in e["noi_dung"]), None)
    beeps = [e for e in log if e["loai"] == "BÍP"]
    back = first("NÓI", sc.AUTO_RETURN_TEXT)
    stops_during_ocr = [e for e in log if e["loai"] == "DỪNG LỜI ĐANG ĐỌC" and press
                        and press["t"] < e["t"] < (back["t"] if back else 1e9)]
    spoken_after = [e for e in log if back and e["loai"] == "NÓI" and e["t"] > back["t"]
                    and ("phía" in e["noi_dung"] or "bên" in e["noi_dung"])]
    summary = {
        "kieu_canh_bao_o_che_do_theo_yeu_cau": c.on_demand_high_alert,
        "tu_ve_sau_giay_cau_hinh": c.auto_return_warning_sec,
        "so_tieng_bip_trong_luc_ocr": len(beeps),
        "nhip_bip_s": [round(b["t"] - a["t"], 2) for a, b in zip(beeps, beeps[1:])],
        "so_lan_dung_loi_dang_doc_trong_luc_ocr": len(stops_during_ocr),
        "doc_xong_ket_qua_luc_s": result["t"] if result else None,
        "tu_ve_canh_bao_luc_s": back["t"] if back else None,
        "canh_bao_bang_loi_sau_khi_ve": [e["noi_dung"] for e in spoken_after][:3],
        "dat": bool(beeps) and not stops_during_ocr and back is not None and bool(spoken_after),
    }
    report = {"mo_ta": __doc__.strip().splitlines()[0], "tom_tat": summary, "nhat_ky": log,
              "che_do": [list(m) for m in modes], "metrics_cuoi": c.metrics.get_summary()}
    print("\n===== NHẬT KÝ =====")
    for e in log:
        print(f"t={e['t']:>6} {e['loai']:18} {e['noi_dung']}")
    print("\n===== TÓM TẮT =====")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1, default=float)
        print("saved", args.out)


if __name__ == "__main__":
    main()
