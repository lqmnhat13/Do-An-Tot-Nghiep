#!/usr/bin/env python3
"""Đo độ trễ ĐẦU–CUỐI với camera thật và giọng đọc (TTS) thật, tách từng chặng.

Trả lời phản biện (phiếu A, ý 7): "độ trễ từ lúc vật xuất hiện đến khi người dùng nghe cảnh báo chưa
được đo (TTS mô phỏng)". Mọi mốc thời gian dùng chung đồng hồ time.monotonic() của macOS
(mach_absolute_time, dùng chung giữa các tiến trình), micro đo lúc âm thanh THỰC SỰ phát ra loa.

Chế độ:
  camera   --cam N  Độ trễ màn hình -> camera (glass-to-frame, gồm cả độ trễ hiển thị của màn hình).
                    Màn hình nháy đen/trắng toàn màn hình; camera thấy độ sáng đổi (camera trước của
                    MacBook thấy mặt người ngồi được màn hình chiếu sáng; camera iPhone hướng vào màn hình).
                    Mốc: vẽ xong khung trắng -> khung hình camera đầu tiên sáng lên quá nửa bước nhảy.
  loa               Độ trễ lệnh phát -> micro nghe thấy, dùng đúng TTSEngine của app: clip dựng sẵn (đường
                    cảnh báo thật), lệnh `say` (câu chưa có clip) và tiếng bíp song song (chế độ đọc chữ).
  dau-cuoi --cam N  app.py thật (YOLO, độ sâu, ByteTrack, FSM, hàng đợi âm thanh, TTS thật, loa thật) dùng
                    camera N hướng vào màn hình. Màn hình đen, rồi hiện ảnh người cỡ lớn; micro đo lúc nghe
                    thấy câu cảnh báo. App được gắn ghi mốc (không đổi hành vi) để tách chặng:
                    hiện ảnh -> camera nhận khung đổi sáng -> FSM ra HIGH -> lệnh phát -> nghe thấy.
  app               (nội bộ) tiến trình app có ghi mốc, do chế độ dau-cuoi khởi chạy.

Ví dụ (máy đo 2026-12-02):
  python scripts/do_tre_dau_cuoi_that.py camera --cam 0 --lan 30 --out .../camera_facetime.json
  python scripts/do_tre_dau_cuoi_that.py loa --lan 20 --out .../loa_tts.json
  python scripts/do_tre_dau_cuoi_that.py dau-cuoi --cam 1 --lan 30 --out .../dau_cuoi.json

Sai số đã biết: mốc "hiện ảnh" là lúc lệnh vẽ trả về, màn hình còn cần ~1 khung quét (≤ 17 ms ở 60 Hz) và
thời gian đáp ứng LCD, nên số đo LỚN hơn thực tế một chút; micro chia khối 10 ms.
"""
import argparse
import json
import os
import random
import signal
import subprocess
import sys
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))


# ---------------------------------------------------------------- tiện ích chung
def thong_ke(values, seed=0):
    """p50/p95/trung bình + KTC 95 % của trung vị (bootstrap 2000 lần)."""
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if v.size == 0:
        return None
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(v, size=(2000, v.size), replace=True), axis=1)
    return {"n": int(v.size), "p50": float(np.median(v)), "p95": float(np.percentile(v, 95)),
            "trung_binh": float(v.mean()), "do_lech_chuan": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "nho_nhat": float(v.min()), "lon_nhat": float(v.max()),
            "ktc95_trung_vi": [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))]}


def in_gon(name, st):
    if not st:
        print(f"  {name}: không có số đo")
        return
    print(f"  {name}: p50 {st['p50']:.0f} ms [{st['ktc95_trung_vi'][0]:.0f}; {st['ktc95_trung_vi'][1]:.0f}], "
          f"p95 {st['p95']:.0f} ms, min {st['nho_nhat']:.0f}, max {st['lon_nhat']:.0f}, n={st['n']}")


class ManHinh:
    """Cửa sổ OpenCV toàn màn hình; show() trả về mốc monotonic ngay sau khi vẽ xong."""

    def __init__(self, ten="Do tre (Esc de dung)"):
        import cv2
        self.cv2 = cv2
        self.ten = ten
        cv2.namedWindow(ten, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(ten, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        self.dung = False

    def show(self, img):
        self.cv2.imshow(self.ten, img)
        if self.cv2.waitKey(1) == 27:
            self.dung = True
        return time.monotonic()

    def giu(self, img, giay):
        end = time.monotonic() + giay
        while time.monotonic() < end and not self.dung:
            self.cv2.imshow(self.ten, img)
            if self.cv2.waitKey(15) == 27:
                self.dung = True

    def dong(self):
        self.cv2.destroyAllWindows()
        for _ in range(5):
            self.cv2.waitKey(1)


def anh_nguoi(w=1440, h=900, zoom=1.5, cx=0.62, cy=0.5):
    """Ảnh người cỡ lớn: zidane.jpg của ultralytics phóng 1,5 lần quanh hai người, tỉ lệ màn hình.
    Thử qua app thật (video, 2026-12-02): độ gần 0,79-0,82 -> HIGH "người phía trước"; ảnh gốc chưa phóng
    chỉ 0,66-0,74 (MEDIUM, không có tiếng)."""
    import cv2
    import ultralytics
    img = cv2.imread(os.path.join(os.path.dirname(ultralytics.__file__), "assets", "zidane.jpg"))
    ih, iw = img.shape[:2]
    cw = int(iw / zoom)
    ch = int(cw * h / w)
    if ch > ih:
        ch = ih
        cw = int(ch * w / h)
    x0 = int(np.clip(cx * iw - cw / 2, 0, iw - cw))
    y0 = int(np.clip(cy * ih - ch / 2, 0, ih - ch))
    return cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (w, h))


def anh_nen(path, w=1440, h=900):
    """Nền giữa hai lượt: ảnh cảnh trống ở xa (không gây cảnh báo). Màn hình ĐEN không dùng được vì mô hình
    độ sâu coi khung tối là "vật cản" rất gần (đã thử 2026-12-02)."""
    import cv2
    if not path:
        return np.zeros((h, w, 3), np.uint8)
    img = cv2.imread(path)
    ih, iw = img.shape[:2]
    if iw / ih > w / h:
        nw = int(ih * w / h)
        img = img[:, (iw - nw) // 2:(iw - nw) // 2 + nw]
    else:
        nh = int(iw * h / w)
        img = img[(ih - nh) // 2:(ih - nh) // 2 + nh]
    return cv2.resize(img, (w, h))


class MicRaw:
    """Thu micro, giữ nguyên mẫu kèm mốc ADC phần cứng (cùng đồng hồ time.monotonic())."""

    def __init__(self, sr=16000, block=160):
        import sounddevice as sd
        self.sr = sr
        self.lock = threading.Lock()
        self.blocks = []
        self.lech = []
        self.stream = sd.InputStream(samplerate=sr, channels=1, blocksize=block, dtype="float32",
                                     latency="low", callback=self._cb)

    def _cb(self, indata, frames, t, status):
        now = time.monotonic()
        adc = float(getattr(t, "inputBufferAdcTime", 0.0) or 0.0)
        start = adc if 0.0 < now - adc < 1.0 else now - frames / self.sr
        with self.lock:
            self.blocks.append((start, indata[:, 0].copy()))
            if len(self.lech) < 5000:
                self.lech.append(now - start)

    def doan(self, t_from, t_to):
        """(mốc mẫu đầu, tín hiệu) trong [t_from, t_to]."""
        with self.lock:
            bl = [b for b in self.blocks if b[0] + len(b[1]) / self.sr >= t_from and b[0] <= t_to]
        if not bl:
            return None, np.zeros(0, np.float32)
        x = np.concatenate([b[1] for b in bl])
        t0 = bl[0][0]
        i0 = max(0, int((t_from - t0) * self.sr))
        i1 = int((t_to - t0) * self.sr)
        return t0 + i0 / self.sr, x[i0:i1]

    def adc_lag_ms(self):
        with self.lock:
            return float(np.median(self.lech) * 1000) if self.lech else None


def mau_tieng(path, sr=16000):
    """Dạng sóng mẫu của một clip (float) và độ dài khoảng lặng đầu clip (giây)."""
    from src.audio.tts_engine import load_wav_mono
    x = load_wav_mono(path, rate=sr).astype(np.float32) / 32768.0
    nz = np.where(np.abs(x) > 0.05 * np.abs(x).max())[0]
    return x, (nz[0] / sr if nz.size else 0.0)


def khop_mau(mic, mau, t_from, t_to, nguong_ncc=0.25):
    """Lọc khớp: thời điểm (theo micro) MẪU ĐẦU của clip ``mau`` bắt đầu trong [t_from, t_to].

    Tương quan chéo chuẩn hoá (NCC) giữa tín hiệu micro và clip; trả (mốc, NCC) hoặc (None, NCC)
    nếu đỉnh tương quan thấp hơn ngưỡng."""
    from scipy.signal import fftconvolve
    sr = mic.sr
    t0, x = mic.doan(t_from, t_to + len(mau) / sr + 0.05)
    if t0 is None or len(x) < len(mau) + 1:
        return None, 0.0
    c = fftconvolve(x, mau[::-1], mode="valid")
    e = np.sqrt(np.maximum(fftconvolve(x * x, np.ones(len(mau)), mode="valid"), 1e-12)) * np.linalg.norm(mau)
    ncc = c / e
    n_lag = min(len(ncc), int((t_to - t0) * sr) + 1)
    if n_lag <= 0:
        return None, 0.0
    k = int(np.argmax(ncc[:n_lag]))
    return (t0 + k / sr if ncc[k] >= nguong_ncc else None), float(ncc[k])


def gan_moc_dac(ghi):
    """Ghi mốc DAC phần cứng (PortAudio outputBufferDacTime, cùng đồng hồ monotonic) của mẫu đầu tiên
    mỗi clip / tiếng bíp mà _ClipOutput của app phát. Chỉ bọc, không đổi hành vi. Gọi TRƯỚC khi tạo stream."""
    from src.audio import tts_engine as te
    goc_cb = te._ClipOutput._callback

    def cb(self, outdata, frames, time_info, status):
        clip_moi = self._data is not None and self._pos == 0
        bip_moi = self._overlay is not None and self._overlay_pos == 0
        goc_cb(self, outdata, frames, time_info, status)
        if clip_moi or bip_moi:
            ghi(ev="dac", t_dac=float(time_info.outputBufferDacTime), loai="clip" if clip_moi else "bip")
    te._ClipOutput._callback = cb


# ---------------------------------------------------------------- 1. camera
def che_do_camera(args):
    import cv2
    cap = cv2.VideoCapture(args.cam, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được camera {args.cam}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.rong_cam)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.cao_cam)
    cap.set(cv2.CAP_PROP_FPS, 30)
    frames, lock, chay = [], threading.Lock(), [True]

    def doc():
        while chay[0]:
            ok, f = cap.read()
            t = time.monotonic()           # giống CameraManager: mốc lấy ngay sau cap.read()
            if ok:
                with lock:
                    frames.append((t, float(f[::8, ::8].mean())))

    th = threading.Thread(target=doc, daemon=True)
    th.start()
    man = ManHinh()
    den = np.zeros((900, 1440, 3), np.uint8)
    trang = np.full_like(den, 255)
    rng = random.Random(11)
    man.giu(den, 3.0)                       # camera ổn định phơi sáng
    moc = []
    for k in range(args.lan):
        if man.dung:
            break
        man.giu(den, 1.0 + rng.uniform(0, 0.8))
        t_on = man.show(trang)
        man.giu(trang, 1.2)
        moc.append(t_on)
    man.giu(den, 0.5)
    chay[0] = False
    th.join(timeout=2)
    cap.release()
    man.dong()

    t = np.array([f[0] for f in frames])
    s = np.array([f[1] for f in frames])
    rows = []
    for k, t_on in enumerate(moc):
        before = s[(t >= t_on - 0.5) & (t < t_on)]
        after = s[(t >= t_on + 0.7) & (t <= t_on + 1.15)]
        if before.size == 0 or after.size == 0:
            continue
        b, a = float(np.median(before)), float(np.median(after))
        buoc = a - b
        row = {"lan": k + 1, "sang_truoc": b, "sang_sau": a, "do_tre_ms": None}
        if buoc >= args.buoc_sang_toi_thieu:
            thr = b + 0.5 * buoc
            idx = np.where((t >= t_on) & (s >= thr))[0]
            if idx.size:
                row["do_tre_ms"] = (t[idx[0]] - t_on) * 1000.0
        rows.append(row)
        print(f"[{k + 1}] sáng {b:.1f} -> {a:.1f}: "
              + (f"{row['do_tre_ms']:.0f} ms" if row["do_tre_ms"] is not None else "không thấy đổi sáng"))
    fps = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 else None
    gaps = np.diff(t) * 1000 if len(t) > 1 else np.array([])
    report = {
        "mo_ta": "Độ trễ màn hình -> camera (vẽ xong khung trắng -> khung hình camera đầu tiên sáng quá nửa bước)",
        "camera": args.cam, "do_phan_giai_yeu_cau": [args.rong_cam, args.cao_cam],
        "fps_do_duoc": fps, "khoang_cach_khung_ms_p50": float(np.median(gaps)) if gaps.size else None,
        "do_tre_ms": thong_ke([r["do_tre_ms"] for r in rows]),
        "so_luot": len(moc), "luot_khong_thay_doi_sang": sum(r["do_tre_ms"] is None for r in rows),
        "ghi_chu": "Gồm độ trễ hiển thị của màn hình MacBook và thời gian phơi sáng/truyền/giải mã của camera; "
                   "chưa gồm thời gian chờ worker detection.",
        "tham_so": vars(args), "cac_luot": rows,
    }
    luu(report, args.out)
    in_gon("màn hình -> camera", report["do_tre_ms"])
    print(f"  fps đo được: {fps:.1f}" if fps else "")


# ---------------------------------------------------------------- 2. loa
def che_do_loa(args):
    import yaml
    from src.audio.tts_engine import TTSEngine
    from src.fusion.alert_aggregator import AlertAggregator
    app_cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "app_config.yaml"), encoding="utf-8"))
    fusion = yaml.safe_load(open(os.path.join(ROOT, "configs", "fusion_rules.yaml"), encoding="utf-8"))
    audio = app_cfg.get("audio", {})
    voice, rate = audio.get("voice", "Linh"), int(audio.get("speech_rate_wpm", 240))
    texts = AlertAggregator.alert_texts([fusion.get("labels_vi", {}).get("person", "người")])
    clip_dir = os.path.join(ROOT, audio.get("alert_clip_dir", "assets/audio/tts_cache"))
    dac = []
    gan_moc_dac(lambda **kw: dac.append(kw["t_dac"]))
    eng = TTSEngine(voice=voice, speech_rate_wpm=rate, clip_dir=clip_dir)
    eng.prerender(texts)
    eng.warm_up()
    eng_say = TTSEngine(voice=voice, speech_rate_wpm=rate, clip_dir=None)
    bip = os.path.join(ROOT, "assets", "audio", "canh_bao_bip.wav")
    duong = {"clip": lambda i: eng.speak(texts[i % len(texts)]),
             "say": lambda i: eng_say.speak(texts[i % len(texts)]),
             "bip": lambda i: eng.play_earcon(bip)}
    import tempfile
    tmp = tempfile.mkdtemp(prefix="mau_say_")
    mau = {}
    for i, text in enumerate(texts):
        mau[("clip", i)] = mau_tieng(eng.clip_path(text))
        wav = os.path.join(tmp, f"{i}.wav")
        subprocess.run(["say", "-v", voice, "-r", str(rate), "--file-format=WAVE", "--data-format=LEI16@22050",
                        "-o", wav, text], check=True)
        mau[("say", i)] = mau_tieng(wav)
    for i in range(len(texts)):
        mau[("bip", i)] = mau_tieng(bip)
    plan = [d for d in duong for _ in range(args.lan)]
    random.Random(5).shuffle(plan)
    mic = MicRaw(args.samplerate, args.khoi)
    rows = []
    with mic.stream:
        time.sleep(1.5)
        for i, d in enumerate(plan):
            time.sleep(1.6 + random.uniform(0, 0.8))
            t_cmd = time.monotonic()
            duong[d](i)
            time.sleep(2.4)
            sig, lead = mau[(d, i % len(texts))]
            t_mau, ncc = khop_mau(mic, sig, t_cmd, t_cmd + 2.0)
            eng.stop()
            eng_say.stop()
            ms = None if t_mau is None else (t_mau + lead - t_cmd) * 1000.0
            d_dac = [x for x in dac if t_cmd <= x <= t_cmd + 2.0]
            ms_dac = (d_dac[0] + lead - t_cmd) * 1000.0 if d_dac else None
            rows.append({"lan": i + 1, "duong": d, "cau": texts[i % len(texts)] if d != "bip" else "bíp",
                         "do_tre_ms": ms, "lenh_den_dac_ms": ms_dac, "ncc": ncc, "lang_dau_clip_ms": lead * 1000,
                         "micro_tru_dac_ms": None if ms is None or ms_dac is None else ms - ms_dac})
            print(f"[{i + 1}/{len(plan)}] {d}: " + ("KHÔNG nghe thấy" if ms is None else f"{ms:.0f} ms")
                  + (f" (DAC {ms_dac:.0f} ms)" if ms_dac is not None else "") + f" NCC {ncc:.2f}")
    eng.close()
    report = {"mo_ta": "Độ trễ lệnh phát của TTSEngine -> micro nghe thấy (loa MacBook, micro trong)",
              "giong": voice, "toc_do_wpm": rate, "cau": texts,
              "theo_duong": {d: thong_ke([r["do_tre_ms"] for r in rows if r["duong"] == d]) for d in duong},
              "lenh_den_dac_theo_duong": {d: thong_ke([r["lenh_den_dac_ms"] for r in rows if r["duong"] == d])
                                          for d in duong},
              "micro_tru_dac_ms": thong_ke([r["micro_tru_dac_ms"] for r in rows]),
              "callback_micro_sau_adc_ms": mic.adc_lag_ms(),
              "cach_do": "Lọc khớp (NCC) tín hiệu micro với dạng sóng clip; mốc = mẫu có tiếng đầu tiên của clip "
                         "(đã cộng khoảng lặng đầu clip). DAC: mốc phần cứng mẫu đầu clip + khoảng lặng đầu.",
              "bo_lo": {d: sum(1 for r in rows if r["duong"] == d and r["do_tre_ms"] is None) for d in duong},
              "tham_so": vars(args), "cac_luot": rows}
    luu(report, args.out)
    for d in duong:
        in_gon(f"lệnh -> nghe ({d})", report["theo_duong"][d])


# ---------------------------------------------------------------- 3. app có ghi mốc (tiến trình con)
def che_do_app(args):
    os.chdir(ROOT)
    out = open(args.log, "a", encoding="utf-8", buffering=1)
    lock = threading.Lock()

    def ghi(**kw):
        kw["t"] = time.monotonic()
        with lock:
            out.write(json.dumps(kw, ensure_ascii=False) + "\n")

    import cv2
    from src.camera import camera_manager as cm
    goc_doc = cm.CameraManager._read_frame

    def doc(self):
        ok, f = goc_doc(self)
        if ok and f is not None:
            g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (8, 8), interpolation=cv2.INTER_AREA)
            ghi(ev="khung", sang=round(float(g.mean()), 2), luoi=g.flatten().tolist())
        return ok, f
    cm.CameraManager._read_frame = doc

    from src.fusion import risk_fsm as rf
    goc_update = rf.RiskFSM.update

    def update(self, sync_pair, current_mono=None):
        res = goc_update(self, sync_pair, current_mono)
        ghi(ev="fsm", t_khung=sync_pair.detection_result.timestamp_mono, cl=sync_pair.data_quality.name,
            so_vat=len(sync_pair.detection_result.detections),
            high=[a.class_name for a in res if a.risk_level.name == "HIGH"],
            gan=[round(a.relative_proximity, 2) for a in res])
        return res
    rf.RiskFSM.update = update

    from src.audio import tts_engine as te
    for ten in ("speak", "play_sound", "play_earcon"):
        goc = getattr(te.TTSEngine, ten)

        def boc(self, x, _goc=goc, _ten=ten):
            ghi(ev="am_thanh", ham=_ten, noi_dung=x if _ten == "speak" else os.path.basename(x))
            return _goc(self, x)
        setattr(te.TTSEngine, ten, boc)
    goc_play = te._ClipOutput.play

    def play(self, data):
        r = goc_play(self, data)
        ghi(ev="dem_loa", mau=int(len(data)))
        return r
    te._ClipOutput.play = play
    gan_moc_dac(ghi)

    sys.argv = ["app.py", "--source", args.nguon or str(args.cam), "--no-gui"]
    if args.thoi_luong:
        sys.argv += ["--duration", str(args.thoi_luong)]
    import app
    ghi(ev="khoi_dong")
    app.main()
    ghi(ev="ket_thuc")


# ---------------------------------------------------------------- 4. đầu–cuối
def doc_log(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def che_do_dau_cuoi(args):
    log = args.log or os.path.splitext(args.out)[0] + "_su_kien.jsonl"
    if os.path.exists(log):
        os.remove(log)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    con = subprocess.Popen([sys.executable, os.path.abspath(__file__), "app", "--cam", str(args.cam), "--log", log],
                           cwd=ROOT, env=env, stdout=open(log + ".stdout.txt", "w"), stderr=subprocess.STDOUT)
    man = ManHinh()
    den = anh_nen(args.nen)
    nguoi = anh_nguoi()
    print("Chờ app nạp model và có dữ liệu VALID...", flush=True)
    t_wait = time.monotonic()
    while time.monotonic() - t_wait < 180 and not man.dung:
        man.giu(den, 0.5)
        if con.poll() is not None:
            raise SystemExit("App đã thoát sớm, xem " + log + ".stdout.txt")
        if os.path.exists(log) and any(r.get("ev") == "fsm" and r.get("cl") == "VALID" for r in doc_log(log)):
            break
    man.giu(den, args.cho_on_dinh)       # để câu "hệ thống đã sẵn sàng" lúc khởi động đọc xong
    mic = MicRaw(args.samplerate, args.khoi)
    rng = random.Random(2026)
    moc = []
    with mic.stream:
        time.sleep(1.0)
        for k in range(args.lan):
            if man.dung:
                break
            man.giu(den, args.nghi + rng.uniform(0, args.nghi_ngau_nhien))
            t_on = man.show(nguoi)
            man.giu(nguoi, args.hien)
            t_off = man.show(den)
            man.giu(den, max(0.0, args.cho_toi_da - args.hien))
            moc.append({"lan": k + 1, "t_hien": t_on, "t_tat": t_off})
            am = [e for e in doc_log(log) if e.get("ev") == "am_thanh" and t_on <= e["t"] <= t_on + args.cho_toi_da]
            print(f"[{k + 1}/{args.lan}] " + (f"lệnh phát sau {(am[0]['t'] - t_on) * 1000:.0f} ms: {am[0]['noi_dung']}"
                                             if am else "không có lệnh phát"), flush=True)
        time.sleep(1.0)
    man.dong()
    con.send_signal(signal.SIGINT)
    try:
        con.wait(timeout=20)
    except subprocess.TimeoutExpired:
        con.kill()
    su_kien = doc_log(log)
    nghe_bang_micro(moc, su_kien, mic, args)
    if args.luu_am_thanh:
        import wave
        _, x = mic.doan(moc[0]["t_hien"] - 10, moc[-1]["t_hien"] + 10)
        with wave.open(args.luu_am_thanh, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(mic.sr)
            w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    phan_tich_dau_cuoi(moc, su_kien, args, log)


def nghe_bang_micro(moc, su_kien, mic, args):
    """Với mỗi lượt: lúc micro nghe thấy tiếng chuông cảnh báo và lúc bắt đầu nghe LỜI cảnh báo (lọc khớp
    với đúng tệp âm thanh app đã phát), cộng khoảng lặng đầu tệp."""
    import yaml
    from src.audio.tts_engine import TTSEngine
    audio = yaml.safe_load(open(os.path.join(ROOT, "configs", "app_config.yaml"), encoding="utf-8")).get("audio", {})
    eng = TTSEngine(voice=audio.get("voice", "Linh"), speech_rate_wpm=int(audio.get("speech_rate_wpm", 240)),
                    clip_dir=os.path.join(ROOT, audio.get("alert_clip_dir", "assets/audio/tts_cache")))
    am = [e for e in su_kien if e.get("ev") == "am_thanh"]
    cache = {}

    def mau_cua(e):
        path = (os.path.join(ROOT, "assets", "audio", e["noi_dung"]) if e["ham"] != "speak"
                else eng.clip_path(e["noi_dung"]))
        if path not in cache:
            cache[path] = mau_tieng(path) if path and os.path.exists(path) else None
        return cache[path]

    for m in moc:
        cmd = [e for e in am if m["t_hien"] <= e["t"] <= m["t_hien"] + args.cho_toi_da]
        m["t_nghe"] = m["t_nghe_loi"] = None
        m["ncc_chuong"] = m["ncc_loi"] = None
        if not cmd:
            continue
        for key, ev in (("", cmd[0]), ("_loi", next((e for e in cmd if e["ham"] == "speak"), None))):
            if ev is None:
                continue
            mm = mau_cua(ev)
            if mm is None:
                continue
            t_m, ncc = khop_mau(mic, mm[0], ev["t"], ev["t"] + 1.0)
            m["t_nghe" + key] = None if t_m is None else t_m + mm[1]
            m["ncc_chuong" if key == "" else "ncc_loi"] = ncc
            m["lang_dau" + (key or "_chuong") + "_ms"] = mm[1] * 1000


def phan_tich_dau_cuoi(moc, su_kien, args, log_path):
    khung = [e for e in su_kien if e.get("ev") == "khung" and "luoi" in e]
    tk = np.array([e["t"] for e in khung])
    lk = np.array([e["luoi"] for e in khung], dtype=float).reshape(len(khung), -1)
    fsm = [e for e in su_kien if e.get("ev") == "fsm"]
    am = [e for e in su_kien if e.get("ev") == "am_thanh"]
    dac = [e for e in su_kien if e.get("ev") == "dac"]
    rows = []

    def ms(a, b):
        return None if a is None or b is None else (b - a) * 1000.0
    for m in moc:
        t_on, cua_so = m["t_hien"], m["t_hien"] + args.cho_toi_da
        r = dict(m)
        # Loại lượt có lệnh phát trong --loai-truoc giây trước khi hiện ảnh: khoảng cách tối thiểu giữa hai
        # cảnh báo (3,5 s) có thể làm cảnh báo của lượt này bị hoãn, số đo sẽ không phải độ trễ thật.
        r["am_thanh_truoc"] = [e["noi_dung"] for e in am if t_on - args.loai_truoc <= e["t"] < t_on]
        before = lk[(tk >= t_on - 0.5) & (tk < t_on)]
        after = lk[(tk >= t_on + 0.6) & (tk <= t_on + min(args.hien, 1.2))]
        r["t_camera"] = None
        if before.size and after.size:
            base = np.median(before, axis=0)
            buoc = float(np.linalg.norm(np.median(after, axis=0) - base))
            r["buoc_doi_khung"] = buoc
            if buoc >= args.buoc_doi_toi_thieu:
                dist = np.linalg.norm(lk - base, axis=1)
                idx = np.where((tk >= t_on) & (dist >= 0.5 * buoc))[0]
                if idx.size:
                    r["t_camera"] = float(tk[idx[0]])
        t_cam = r["t_camera"] if r["t_camera"] is not None else t_on
        hi = [e for e in fsm if t_on <= e["t"] <= cua_so and args.vat in e["high"] and e["t_khung"] >= t_cam - 1e-3]
        r["t_fsm_high"] = hi[0]["t"] if hi else None
        r["t_khung_high"] = hi[0]["t_khung"] if hi else None
        r["vat_high"] = hi[0]["high"] if hi else None
        cmd = [e for e in am if t_on <= e["t"] <= cua_so]
        r["t_lenh"] = cmd[0]["t"] if cmd else None
        r["lenh"] = cmd[0]["noi_dung"] if cmd else None
        loi = next((e for e in cmd if e["ham"] == "speak"), None)
        r["t_lenh_loi"] = loi["t"] if loi else None
        r["loi"] = loi["noi_dung"] if loi else None
        # Lệnh đầu tiên phải do kích thích gây ra: FSM ngay trước lệnh có vật kích thích ở mức HIGH.
        truoc = [e for e in fsm if r["t_lenh"] is not None and e["t"] <= r["t_lenh"] + 1e-4]
        r["do_kich_thich"] = bool(truoc and args.vat in truoc[-1]["high"] and truoc[-1]["t"] >= t_on)
        dc = [e for e in dac if r["t_lenh"] is not None and r["t_lenh"] <= e["t_dac"] <= r["t_lenh"] + 1.0]
        r["t_dac"] = dc[0]["t_dac"] + (m.get("lang_dau_chuong_ms") or 0.0) / 1000 if dc else None
        r["hop_le"] = not r["am_thanh_truoc"] and (r["t_lenh"] is None or r["do_kich_thich"])
        r["dau_cuoi_ms"] = ms(t_on, r["t_nghe"])
        r["dau_cuoi_loi_ms"] = ms(t_on, r.get("t_nghe_loi"))
        r["dau_cuoi_den_dac_ms"] = ms(t_on, r["t_dac"])
        r["chang_ms"] = {"man_hinh_den_camera": ms(t_on, r["t_camera"]),
                         "camera_den_fsm_high": ms(r["t_camera"], r["t_fsm_high"]),
                         "khung_high_den_fsm_xong": ms(r["t_khung_high"], r["t_fsm_high"]),
                         "fsm_high_den_lenh_phat": ms(r["t_fsm_high"], r["t_lenh"]),
                         "lenh_phat_den_dac": ms(r["t_lenh"], r["t_dac"]),
                         "dac_den_micro": ms(r["t_dac"], r["t_nghe"]),
                         "lenh_phat_den_nghe_thay": ms(r["t_lenh"], r["t_nghe"]),
                         "chuong_den_loi": ms(r["t_nghe"], r.get("t_nghe_loi"))}
        rows.append(r)
    ok = [r for r in rows if r["hop_le"]]
    co = [r for r in ok if r["dau_cuoi_ms"] is not None]
    report = {
        "mo_ta": "Độ trễ đầu–cuối: ảnh người hiện trên màn hình trước camera -> micro nghe thấy cảnh báo (app thật)",
        "camera": args.cam,
        "so_luot": len(rows), "luot_hop_le": len(ok),
        "luot_bi_loai_vi_co_am_thanh_truoc": sum(bool(r["am_thanh_truoc"]) for r in rows),
        "luot_bi_loai_vi_lenh_dau_khong_do_kich_thich": sum(not r["am_thanh_truoc"] and r["t_lenh"] is not None
                                                            and not r["do_kich_thich"] for r in rows),
        "luot_khong_co_lenh_phat": sum(r["t_lenh"] is None for r in ok),
        "luot_khong_nghe_thay": sum(r["t_lenh"] is not None and r["dau_cuoi_ms"] is None for r in ok),
        "dau_cuoi_ms": thong_ke([r["dau_cuoi_ms"] for r in co]),
        "dau_cuoi_den_dac_ms_can_duoi": thong_ke([r["dau_cuoi_den_dac_ms"] for r in co]),
        "dau_cuoi_bat_dau_loi_ms": thong_ke([r["dau_cuoi_loi_ms"] for r in co]),
        "chang_ms": {k: thong_ke([r["chang_ms"][k] for r in co]) for k in rows[0]["chang_ms"]} if rows else None,
        "lenh_phat": sorted({r["lenh"] for r in ok if r["lenh"]}),
        "loi_canh_bao": sorted({r["loi"] for r in ok if r["loi"]}),
        "nhat_ky_su_kien": os.path.basename(log_path),
        "cach_do": ("Mốc hiện ảnh: lệnh vẽ của OpenCV trả về. Camera: khung đầu tiên lưới sáng 8x8 đổi quá nửa bước. "
                    "Nghe thấy: lọc khớp micro với đúng tệp âm thanh app phát (chuông alert_high.wav, rồi clip lời), "
                    "cộng khoảng lặng đầu tệp. DAC: mốc phần cứng PortAudio của mẫu đầu tệp chuông."),
        "tham_so": vars(args), "cac_luot": rows,
    }
    luu(report, args.out)
    in_gon("ĐẦU–CUỐI tới tiếng chuông (micro, cận trên)", report["dau_cuoi_ms"])
    in_gon("ĐẦU–CUỐI tới tiếng chuông (DAC, cận dưới)", report["dau_cuoi_den_dac_ms_can_duoi"])
    in_gon("ĐẦU–CUỐI tới lúc bắt đầu nghe LỜI (micro)", report["dau_cuoi_bat_dau_loi_ms"])
    for k, st in (report["chang_ms"] or {}).items():
        in_gon("  " + k, st)
    print(f"  hợp lệ {len(ok)}/{len(rows)}; không có lệnh {report['luot_khong_co_lenh_phat']}; "
          f"có lệnh nhưng micro không bắt được {report['luot_khong_nghe_thay']}")


def luu(report, out):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("che_do", choices=["camera", "loa", "dau-cuoi", "app", "phan-tich"])
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--lan", type=int, default=30)
    ap.add_argument("--out", default=os.path.join(ROOT, "evaluation", "results", "do_tre_dau_cuoi.json"))
    ap.add_argument("--log", default=None, help="Nhật ký sự kiện của app (JSONL)")
    ap.add_argument("--nguon", default=None, help="app: nguồn khác camera (tệp video) để thử kích thích")
    ap.add_argument("--thoi-luong", type=float, default=None, help="app: chạy chừng này giây rồi thoát")
    ap.add_argument("--rong-cam", type=int, default=1280)
    ap.add_argument("--cao-cam", type=int, default=720)
    ap.add_argument("--buoc-sang-toi-thieu", type=float, default=3.0,
                    help="Bước nhảy độ sáng (0-255) tối thiểu để coi là camera thấy kích thích")
    ap.add_argument("--nen", default=os.path.join(ROOT, "evaluation", "results", "real_data", "2026-12-02",
                                                  "kich_thich", "nen_hanh_lang_nyu1255.jpg"),
                    help="Ảnh nền giữa hai lượt (cảnh trống ở xa); rỗng = màn hình đen")
    ap.add_argument("--buoc-doi-toi-thieu", type=float, default=20.0,
                    help="Độ đổi tối thiểu của lưới sáng 8x8 (chuẩn L2) để coi là camera thấy kích thích")
    ap.add_argument("--hien", type=float, default=3.0, help="Thời gian hiện ảnh người (s)")
    ap.add_argument("--nghi", type=float, default=6.0, help="Màn hình đen tối thiểu giữa hai lượt (s)")
    ap.add_argument("--nghi-ngau-nhien", type=float, default=3.0)
    ap.add_argument("--cho-toi-da", type=float, default=4.0, help="Sau chừng này giây chưa nghe = bỏ lỡ")
    ap.add_argument("--cho-on-dinh", type=float, default=8.0, help="Chờ sau khi app sẵn sàng (s)")
    ap.add_argument("--samplerate", type=int, default=16000)
    ap.add_argument("--khoi", type=int, default=160)
    ap.add_argument("--he-so-nen", type=float, default=3.0)
    ap.add_argument("--nguong-toi-thieu", type=float, default=0.01)
    ap.add_argument("--so-khoi-lien-tiep", type=int, default=5)
    ap.add_argument("--loai-truoc", type=float, default=4.0,
                    help="Loại lượt có lệnh phát âm thanh trong chừng này giây trước khi hiện ảnh")
    ap.add_argument("--vat", default="người", help="Tên tiếng Việt của vật trong ảnh kích thích")
    ap.add_argument("--luu-am-thanh", default=None, help="Lưu bản thu micro (WAV) để kiểm tra lại")
    ap.add_argument("--moc", default=None, help="phan-tich: tệp JSON kết quả dau-cuoi cũ để phân tích lại")
    args = ap.parse_args()
    if args.che_do == "camera":
        che_do_camera(args)
    elif args.che_do == "loa":
        che_do_loa(args)
    elif args.che_do == "app":
        che_do_app(args)
    elif args.che_do == "dau-cuoi":
        che_do_dau_cuoi(args)
    else:
        old = json.load(open(args.moc, encoding="utf-8"))
        keep = ("lan", "t_hien", "t_tat", "t_nghe", "t_nghe_loi", "ncc_chuong", "ncc_loi", "lang_dau_chuong_ms",
                "lang_dau_loi_ms")
        moc = [{k: r.get(k) for k in keep} for r in old["cac_luot"]]
        log = os.path.join(os.path.dirname(os.path.abspath(args.moc)), old["nhat_ky_su_kien"])
        phan_tich_dau_cuoi(moc, doc_log(log), args, log)


if __name__ == "__main__":
    main()
