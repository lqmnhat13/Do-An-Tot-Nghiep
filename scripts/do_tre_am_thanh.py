#!/usr/bin/env python3
"""Đo độ trễ ĐẦU-CUỐI "vật xuất hiện trước camera -> người dùng NGHE thấy cảnh báo" bằng micro.

Phản biện SSRC 444 (phiếu A, ý 7): độ trễ đầu-cuối chưa được đo (TTS mô phỏng); cần đo với TTS
thật và camera thật. Script này đo cả phần loa/driver mà số đo trong phần mềm không thấy được.

Bố trí (một máy, hai cửa sổ Terminal):
  1. Đặt một màn hình lớn (TV hoặc màn hình rời) trước webcam, cách 1,1-1,4 m: ảnh người chiếm gần
     hết khung hình sẽ được ước lượng ≤ 1,5 m (HIGH), còn màn hình đen không bị coi là "vật cản" chung
     (ngưỡng < 1 m). Kéo cửa sổ của script này sang màn hình đó.
  2. Cửa sổ 1:  python app.py --source 0 --no-gui        (âm lượng loa vừa đủ nghe rõ, phòng yên tĩnh)
  3. Cửa sổ 2:  python scripts/do_tre_am_thanh.py --lan 30 --out ket_qua/do_tre_am_thanh.json
     Mỗi lượt: màn hình đen ≥ --nghi giây (đo tiếng ồn nền) -> hiện ảnh người trong --hien giây.
     Độ trễ = thời điểm micro bắt đầu nghe tiếng (vượt ngưỡng nền) - thời điểm ảnh được vẽ lên màn hình.
  Lượt có tiếng ngay trước khi hiện ảnh (cảnh báo lượt trước chưa dứt / báo nhầm) bị loại và đếm riêng.

Sai số đã biết (ghi trong kết quả): độ trễ hiển thị của màn hình (~1-2 khung hình, 16-50 ms, làm số đo
LỚN hơn thực tế một chút) và độ phân giải khối âm thanh (--khoi mẫu). Có thể kiểm chéo bằng cách quay
video slow-motion bằng điện thoại thấy cả màn hình lẫn nghe tiếng.

Kiểm tra cách bố trí TRƯỚC khi đo (không cần app):  python scripts/do_tre_am_thanh.py --tu-kiem 10
  Phát tiếng bíp với độ trễ biết trước rồi đo lại bằng micro; đạt khi sai lệch trung vị trong khoảng
  ±30 ms và bắt được ≥ 9/10 lượt. Micro trong của MacBook có lọc tiếng vọng (khử chính tiếng loa máy) nên
  tín hiệu yếu: nên dùng micro ngoài/tai nghe có micro đặt sát loa, hoặc loa ngoài to hơn.

Cần: sounddevice (đã có trong requirements cho phím Q), quyền micro cho Terminal.
"""
import argparse
import json
import os
import random
import sys
import threading
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def stimulus_image(w, h):
    """Ảnh người cỡ lớn: dùng ảnh mẫu của ultralytics nếu có, không thì ảnh trong assets."""
    candidates = []
    try:
        import ultralytics
        candidates.append(os.path.join(os.path.dirname(ultralytics.__file__), "assets", "zidane.jpg"))
        candidates.append(os.path.join(os.path.dirname(ultralytics.__file__), "assets", "bus.jpg"))
    except Exception:
        pass
    for path in candidates:
        img = cv2.imread(path)
        if img is not None:
            return cv2.resize(img, (w, h))
    raise SystemExit("Không tìm thấy ảnh người mẫu; truyền --anh duong_dan.jpg")


class MicLog:
    """Thu micro liên tục; lưu (thời điểm monotonic của mẫu cuối khối, khối RMS 10 ms)."""

    def __init__(self, samplerate, block):
        import sounddevice as sd
        self.sr = samplerate
        self.block = block
        self.lock = threading.Lock()
        self.times, self.rms = [], []
        self.stream = sd.InputStream(samplerate=samplerate, channels=1, blocksize=block,
                                     dtype="float32", latency="low", callback=self._cb)
        self.input_latency = float(self.stream.latency)

    def _cb(self, indata, frames, t, status):
        now = time.monotonic() - self.input_latency
        x = indata[:, 0]
        hop = max(1, self.sr // 100)  # 10 ms
        n = len(x) // hop
        with self.lock:
            for i in range(n):
                seg = x[i * hop:(i + 1) * hop]
                # thời điểm cuối đoạn i trong khối
                self.times.append(now - (len(x) - (i + 1) * hop) / self.sr)
                self.rms.append(float(np.sqrt(np.mean(seg * seg))))

    def window(self, t_from, t_to):
        with self.lock:
            t = np.asarray(self.times)
            r = np.asarray(self.rms)
        sel = (t >= t_from) & (t <= t_to)
        return t[sel], r[sel]


def onset(times, rms, floor, factor, min_abs, min_run, pre_max=0.0, pre_max_factor=1.2):
    """Thời điểm đầu tiên có ``min_run`` đoạn 10 ms liên tiếp vượt ngưỡng.

    Ngưỡng = max(tối thiểu, hệ số × trung vị nền, 1,2 × mức to nhất của nền ngay trước kích thích):
    tiếng ồn ngắn trong phòng (cửa, bước chân) không bị tính là cảnh báo.
    """
    thr = max(min_abs, factor * floor, pre_max_factor * pre_max)
    run = 0
    for i, v in enumerate(rms):
        run = run + 1 if v >= thr else 0
        if run >= min_run:
            return float(times[i - min_run + 1]), thr
    return None, thr


def self_test(args):
    """Phát tiếng bíp 1 kHz sau độ trễ ngẫu nhiên 200-800 ms; so độ trễ đo bằng micro với độ trễ đặt."""
    import sounddevice as sd
    mic = MicLog(args.samplerate, args.khoi)
    sr_out = 44100
    tone = (0.8 * np.sin(2 * np.pi * 1000 * np.arange(int(0.4 * sr_out)) / sr_out)).astype(np.float32)
    rng = random.Random(7)
    errors, missed = [], 0
    with mic.stream:
        time.sleep(1.0)
        for k in range(args.tu_kiem):
            time.sleep(1.2)
            t0 = time.monotonic()
            delay = rng.uniform(0.2, 0.8)
            time.sleep(delay)
            sd.play(tone, sr_out)
            time.sleep(1.0)
            _, pre = mic.window(t0 - 0.95, t0 - 0.05)
            tt, rr = mic.window(t0, t0 + 1.2)
            t_on, _ = onset(tt, rr, float(np.median(pre)) if pre.size else 0.0, args.he_so_nen,
                            args.nguong_toi_thieu, args.so_khoi_lien_tiep,
                            pre_max=float(np.percentile(pre, 99)) if pre.size else 0.0)
            if t_on is None:
                missed += 1
                print(f"[{k + 1}] đặt {delay * 1000:.0f} ms -> KHÔNG nghe thấy")
                continue
            err = (t_on - t0 - delay) * 1000
            errors.append(err)
            print(f"[{k + 1}] đặt {delay * 1000:.0f} ms -> đo {(t_on - t0) * 1000:.0f} ms (lệch {err:+.0f} ms)")
    med = float(np.median(errors)) if errors else None
    ok = med is not None and abs(med) <= 30 and missed <= max(1, args.tu_kiem // 10)
    print(f"Sai lệch trung vị: {med} ms; bỏ lỡ {missed}/{args.tu_kiem} -> "
          + ("ĐẠT, có thể đo thật." if ok else "CHƯA ĐẠT: dùng micro ngoài đặt sát loa / tăng âm lượng."))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lan", type=int, default=30, help="Số lượt kích thích")
    ap.add_argument("--hien", type=float, default=3.0, help="Thời gian hiện ảnh (s)")
    ap.add_argument("--nghi", type=float, default=5.0, help="Thời gian màn hình đen tối thiểu (s)")
    ap.add_argument("--nghi-ngau-nhien", type=float, default=3.0, help="Cộng thêm ngẫu nhiên 0..x giây")
    ap.add_argument("--cho-toi-da", type=float, default=4.0, help="Không nghe thấy sau chừng này giây = bỏ lỡ")
    ap.add_argument("--anh", default=None)
    ap.add_argument("--rong", type=int, default=1280)
    ap.add_argument("--cao", type=int, default=800)
    ap.add_argument("--samplerate", type=int, default=16000)
    ap.add_argument("--khoi", type=int, default=160, help="Mẫu mỗi khối âm thanh (160 = 10 ms)")
    ap.add_argument("--he-so-nen", type=float, default=3.0, help="Ngưỡng = hệ số × RMS nền")
    ap.add_argument("--nguong-toi-thieu", type=float, default=0.01)
    ap.add_argument("--so-khoi-lien-tiep", type=int, default=5, help="Số đoạn 10 ms liên tiếp vượt ngưỡng")
    ap.add_argument("--tu-kiem", type=int, default=0,
                    help="Chỉ kiểm tra bố trí đo: phát N tiếng bíp có độ trễ biết trước rồi thoát")
    ap.add_argument("--out", default=os.path.join(ROOT, "evaluation", "results", "do_tre_am_thanh.json"))
    args = ap.parse_args()
    if args.tu_kiem:
        return self_test(args)

    img = cv2.imread(args.anh) if args.anh else stimulus_image(args.rong, args.cao)
    img = cv2.resize(img, (args.rong, args.cao))
    black = np.zeros_like(img)
    mic = MicLog(args.samplerate, args.khoi)
    win = "Kich thich do tre (Esc de dung)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.imshow(win, black)
    cv2.waitKey(1)
    trials = []
    rng = random.Random(2026)
    with mic.stream:
        time.sleep(1.0)
        for k in range(args.lan):
            rest = args.nghi + rng.uniform(0, args.nghi_ngau_nhien)
            t_end = time.monotonic() + rest
            while time.monotonic() < t_end:
                cv2.imshow(win, black)
                if cv2.waitKey(20) == 27:
                    break
            cv2.imshow(win, img)
            cv2.waitKey(1)       # vẽ xong khung này mới lấy mốc thời gian
            t0 = time.monotonic()
            t_hide = t0 + args.hien
            while time.monotonic() < max(t_hide, t0 + args.cho_toi_da):
                cv2.imshow(win, img if time.monotonic() < t_hide else black)
                if cv2.waitKey(20) == 27:
                    break
            _, pre = mic.window(t0 - 1.0, t0 - 0.05)
            floor = float(np.median(pre)) if pre.size else 0.0
            tt, rr = mic.window(t0, t0 + args.cho_toi_da)
            # Mức to nhất của nền lấy theo p99 để một mẫu lạc không đẩy ngưỡng lên quá cao.
            pre_max = float(np.percentile(pre, 99)) if pre.size else 0.0
            t_on, thr = onset(tt, rr, floor, args.he_so_nen, args.nguong_toi_thieu, args.so_khoi_lien_tiep,
                              pre_max=pre_max)
            # Lượt có tiếng kéo dài ngay trước khi hiện ảnh (cảnh báo lượt trước chưa dứt) bị loại.
            noisy_before = bool(pre.size and float(np.percentile(pre, 75)) >= max(
                args.nguong_toi_thieu, args.he_so_nen * float(np.percentile(pre, 10))))
            row = {"lan": k + 1, "t0": t0, "nen_rms": floor, "nguong": thr,
                   "co_tieng_truoc_khi_hien": noisy_before,
                   "do_tre_ms": None if t_on is None else (t_on - t0) * 1000.0}
            trials.append(row)
            status = ("BỎ LỠ" if t_on is None else f"{row['do_tre_ms']:.0f} ms") + (
                " (loại: có tiếng trước khi hiện)" if noisy_before else "")
            print(f"[{k + 1}/{args.lan}] {status}", flush=True)
    cv2.destroyAllWindows()

    valid = [t for t in trials if not t["co_tieng_truoc_khi_hien"]]
    lat = [t["do_tre_ms"] for t in valid if t["do_tre_ms"] is not None]
    report = {
        "mo_ta": "Độ trễ từ lúc ảnh người hiện trên màn hình trước camera tới lúc micro nghe thấy cảnh báo",
        "so_luot": len(trials), "luot_hop_le": len(valid), "bo_lo": sum(t["do_tre_ms"] is None for t in valid),
        "luot_bi_loai_vi_co_tieng_truoc": len(trials) - len(valid),
        "do_tre_ms": ({"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
                       "trung_binh": float(np.mean(lat)), "nho_nhat": float(np.min(lat)),
                       "lon_nhat": float(np.max(lat)), "n": len(lat)} if lat else None),
        "sai_so_da_biet": {"do_tre_hien_thi_man_hinh_ms": "khoảng 16-50, làm số đo lớn hơn thực tế",
                           "do_phan_giai_ms": 10.0, "do_tre_dau_vao_micro_da_tru_ms": mic.input_latency * 1000},
        "tham_so": vars(args), "cac_luot": trials,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k not in ("cac_luot", "tham_so")},
                     ensure_ascii=False, indent=1))
    print("saved", args.out)


if __name__ == "__main__":
    sys.exit(main())
