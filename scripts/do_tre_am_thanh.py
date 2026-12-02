#!/usr/bin/env python3
"""Đo độ trễ ĐẦU-CUỐI "vật xuất hiện trước camera -> người dùng NGHE thấy cảnh báo" bằng micro.

LƯU Ý (2026-12-02): phần đo chính của script này dùng nền màn hình ĐEN, mà mô hình độ sâu coi khung tối là
"vật cản" rất gần nên app cảnh báo cả khi chưa hiện ảnh. Dùng scripts/do_tre_dau_cuoi_that.py (nền hành lang,
lọc khớp, tách chặng). Script này vẫn dùng cho --tu-kiem (kiểm định mốc micro so với mốc DAC).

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
  Phát tiếng bíp qua stream mở sẵn, so lúc micro nghe thấy với mốc DAC phần cứng của mẫu đầu tiên; đạt khi
  chênh lệch ổn định (độ lệch chuẩn ≤ 10 ms) và bắt được ≥ 9/10 lượt. Chênh lệch trung vị (~41 ms trên M1)
  là độ bất định của mốc "nghe thấy": số đo bằng micro là cận trên. Micro trong của MacBook có lọc tiếng vọng (khử chính tiếng loa máy) nên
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
    """Thu micro liên tục; lưu (thời điểm giữa đoạn, RMS) cho từng đoạn 10 ms.

    Mốc thời gian lấy từ dấu thời gian PHẦN CỨNG của PortAudio (inputBufferAdcTime: lúc mẫu đầu khối
    qua ADC). Trên macOS đồng hồ này trùng time.monotonic() (đo 2026-12-02: lệch < 0,01 ms). Bản trước
    lấy giờ lúc callback chạy trừ stream.latency, nhưng stream.latency là độ trễ DANH NGHĨA (~228 ms)
    còn thực tế callback chạy sau ADC ~14 ms, nên mốc bị sớm ~210 ms.
    """

    def __init__(self, samplerate, block):
        import sounddevice as sd
        self.sr = samplerate
        self.block = block
        self.lock = threading.Lock()
        self.times, self.rms = [], []
        self.lech_adc = []   # thời điểm callback chạy - thời điểm ADC (để ghi vào kết quả)
        self.stream = sd.InputStream(samplerate=samplerate, channels=1, blocksize=block,
                                     dtype="float32", latency="low", callback=self._cb)
        self.input_latency = float(self.stream.latency)

    def _cb(self, indata, frames, t, status):
        now = time.monotonic()
        adc = float(getattr(t, "inputBufferAdcTime", 0.0) or 0.0)
        start = adc if 0.0 < now - adc < 1.0 else now - frames / self.sr
        x = indata[:, 0]
        hop = max(1, self.sr // 100)  # 10 ms
        n = len(x) // hop
        with self.lock:
            if len(self.lech_adc) < 5000:
                self.lech_adc.append(now - start)
            for i in range(n):
                seg = x[i * hop:(i + 1) * hop]
                self.times.append(start + (i + 0.5) * hop / self.sr)   # giữa đoạn i
                self.rms.append(float(np.sqrt(np.mean(seg * seg))))

    def adc_lag_ms(self):
        with self.lock:
            return float(np.median(self.lech_adc) * 1000) if self.lech_adc else None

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


class ToneOut:
    """Output stream mở sẵn; phát tiếng bíp khi được gọi và ghi thời điểm DAC của mẫu đầu tiên."""

    def __init__(self, sr=44100):
        import sounddevice as sd
        self.sr = sr
        self.tone = (0.8 * np.sin(2 * np.pi * 1000 * np.arange(int(0.4 * sr)) / sr)).astype(np.float32)
        self.lock = threading.Lock()
        self.pos = None
        self.dac = None
        self.stream = sd.OutputStream(samplerate=sr, channels=1, dtype="float32", callback=self._cb)

    def _cb(self, out, frames, t, status):
        out.fill(0)
        with self.lock:
            if self.pos is None:
                return
            if self.pos == 0:
                self.dac = float(t.outputBufferDacTime)
            chunk = self.tone[self.pos:self.pos + frames]
            out[:len(chunk), 0] = chunk
            self.pos += len(chunk)
            if self.pos >= len(self.tone):
                self.pos = None

    def play(self):
        with self.lock:
            self.dac, self.pos = None, 0


def self_test(args):
    """Kiểm định mốc micro bằng mốc DAC của loa: phát bíp qua stream mở sẵn, so lúc micro nghe thấy
    với lúc mẫu đầu tiên ra DAC (PortAudio outputBufferDacTime, cùng đồng hồ monotonic). Hiệu số gồm
    đường âm loa -> micro (~1 ms), xử lý số (DSP) của loa/micro mà mốc DAC/ADC không tính, và độ phân
    giải đoạn 10 ms. Trên MacBook Pro M1 (loa + micro trong) hiệu số ỔN ĐỊNH ~41 ms: lúc người nghe thấy
    thật nằm giữa mốc DAC (cận dưới) và mốc micro (cận trên). Đạt khi độ lệch chuẩn ≤ 10 ms."""
    mic = MicLog(args.samplerate, args.khoi)
    out = ToneOut()
    rng = random.Random(7)
    errors, missed = [], 0
    with mic.stream, out.stream:
        time.sleep(1.0)
        for k in range(args.tu_kiem):
            time.sleep(1.2 + rng.uniform(0, 0.6))
            t_cmd = time.monotonic()
            out.play()
            time.sleep(1.0)
            dac = out.dac
            _, pre = mic.window(t_cmd - 0.95, t_cmd - 0.05)
            tt, rr = mic.window(t_cmd, t_cmd + 0.9)
            t_on, _ = onset(tt, rr, float(np.median(pre)) if pre.size else 0.0, args.he_so_nen,
                            args.nguong_toi_thieu, args.so_khoi_lien_tiep,
                            pre_max=float(np.percentile(pre, 99)) if pre.size else 0.0)
            if t_on is None or dac is None:
                missed += 1
                print(f"[{k + 1}] KHÔNG nghe thấy")
                continue
            err = (t_on - dac) * 1000
            errors.append(err)
            print(f"[{k + 1}] lệnh->DAC {(dac - t_cmd) * 1000:.0f} ms, lệnh->micro {(t_on - t_cmd) * 1000:.0f} ms "
                  f"(micro - DAC {err:+.1f} ms)")
    med = float(np.median(errors)) if errors else None
    sd_err = float(np.std(errors)) if errors else None
    ok = sd_err is not None and sd_err <= 10 and missed <= max(1, args.tu_kiem // 10)
    print(f"micro - DAC: trung vị {med} ms, độ lệch chuẩn {float(np.std(errors)) if errors else None} ms; "
          f"bỏ lỡ {missed}/{args.tu_kiem}; callback chạy sau ADC {mic.adc_lag_ms()} ms -> "
          + ("ĐẠT, có thể đo thật." if ok else "CHƯA ĐẠT: dùng micro ngoài đặt sát loa / tăng âm lượng."))
    if args.out_tu_kiem:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_tu_kiem)), exist_ok=True)
        with open(args.out_tu_kiem, "w", encoding="utf-8") as f:
            json.dump({"mo_ta": "Kiểm định mốc micro so với mốc DAC của loa (bíp 1 kHz, loa + micro trong MacBook)",
                       "micro_tru_dac_ms": errors, "trung_vi_ms": med,
                       "do_lech_chuan_ms": float(np.std(errors)) if errors else None,
                       "bo_lo": missed, "so_luot": args.tu_kiem, "callback_sau_adc_ms": mic.adc_lag_ms(),
                       "do_tre_danh_nghia_micro_ms": mic.input_latency * 1000, "dat": ok},
                      f, ensure_ascii=False, indent=2)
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
    ap.add_argument("--out-tu-kiem", default=None, help="Lưu kết quả --tu-kiem ra JSON")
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
                           "do_phan_giai_ms": 10.0, "moc_micro": "dấu thời gian ADC phần cứng (PortAudio)",
                           "callback_sau_adc_ms": mic.adc_lag_ms()},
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
