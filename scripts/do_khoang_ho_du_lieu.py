"""Đo khoảng hở giữa hai cặp VALID khi app thật chạy OCR, VQA (nạp MLX lần đầu) và đọc tiền.

Dùng để chọn runtime.watchdog_timeout_sec: ngưỡng phải lớn hơn khoảng hở lớn nhất khi hệ thống
khỏe, nếu không app sẽ báo nhầm "dữ liệu độ sâu bị gián đoạn".

Chạy: python scripts/do_khoang_ho_du_lieu.py --out <thư mục>/khoang_ho_app_that.json
      python scripts/do_khoang_ho_du_lieu.py --khung-toi --thoi-luong 28 --out <thư mục>/khung_toi_app_that.json
--khung-toi: video 14 s người tiến lại gần rồi 16 s gần đen (độ sáng ~3), không bấm phím nào;
kiểm tra app nói "Quá tối..." thay vì báo vật cản giả.
Không cần camera/loa/micro (video tổng hợp, giọng đọc được ghi log); cần model đã tải.
"""
import json
import os
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)

from kiem_thu_canh_bao_theo_che_do import make_video  # noqa: E402
import argparse  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--thoi-luong", type=float, default=75.0)
ap.add_argument("--khung-toi", action="store_true")
ap.add_argument("--out", default=None)
args = ap.parse_args()


def make_dark_video(path):
    """0-14 s: người tiến lại gần (bình thường); 14-30 s: gần đen (độ sáng ~3, có nhiễu)."""
    import cv2
    import numpy as np
    tmp = path + ".src.mp4"
    make_video(tmp, seconds=14)
    cap = cv2.VideoCapture(tmp)
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
    last = None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.write(f)
        last = f
    rng = np.random.default_rng(0)
    for _ in range(30 * 16):
        f = last.astype(np.float32) * 0.03 + rng.normal(0, 1.5, last.shape)
        out.write(np.clip(f, 0, 255).astype(np.uint8))
    out.release()

DUR = args.thoi_luong
video = os.path.join(tempfile.mkdtemp(prefix="khoang_ho_"), "nguoi.mp4")
if args.khung_toi:
    make_dark_video(video)
else:
    make_video(video, seconds=int(DUR) + 10)

from src.audio import tts_engine  # noqa: E402
until = [0.0]
log = []
t0 = time.monotonic()


def rec(kind, text=""):
    log.append((round(time.monotonic() - t0, 2), kind, text))


def speak(self, text):
    rec("NÓI", text)
    until[0] = time.monotonic() + min(4.0, 0.06 * len(text))
    return True


tts_engine.TTSEngine.speak = speak
tts_engine.TTSEngine.play_sound = lambda self, f: True
tts_engine.TTSEngine.stop = lambda self: until.__setitem__(0, 0.0)
tts_engine.TTSEngine.is_speaking = lambda self: time.monotonic() < until[0]
tts_engine.TTSEngine.wait_until_done = lambda self, timeout=None: True
tts_engine.TTSEngine.prerender = lambda self, texts: None
tts_engine.TTSEngine.play_earcon = lambda self, f: (rec("BÍP", os.path.basename(f)), True)[1]

from src.runtime import system_coordinator as sc  # noqa: E402
holder = {}
orig = sc.SystemCoordinator.__init__


def init(self, *a, **k):
    orig(self, *a, **k)
    holder["c"] = self


sc.SystemCoordinator.__init__ = init
gaps = []  # (t_tương_đối, khoảng hở, chế độ)
problems = []


def driver():
    while "c" not in holder or holder["c"]._started_at is None:
        time.sleep(0.05)
    c = holder["c"]
    orig_check = c._check_health

    def check(now):
        p = orig_check(now)
        if p:
            problems.append((round(now - t0, 2), p, c._selected_mode))
        return p
    c._check_health = check

    plan = [(8, "OCR", c.trigger_ocr), (25, "VQA", lambda: c.trigger_vqa("Phía trước có gì?")),
            (50, "VQA2", lambda: c.trigger_vqa("Có bao nhiêu người?")),
            (62, "TIỀN", c.trigger_currency)]
    if args.khung_toi:
        plan.clear()
    start = time.monotonic()
    last_valid = None
    while time.monotonic() - t0 < DUR + 5:
        el = time.monotonic() - start
        while plan and el >= plan[0][0]:
            _, name, fn = plan.pop(0)
            if c._selected_mode != "WARNING":
                c.enter_warning_mode()
                time.sleep(0.3)
            rec("PHÍM", f"{name} -> {fn()}")
        lv = c._last_valid_pair_time
        if lv is not None:
            if last_valid is not None and lv != last_valid:
                gaps.append((round(lv - t0, 2), lv - last_valid, c._selected_mode))
            last_valid = lv
        time.sleep(0.01)


threading.Thread(target=driver, daemon=True).start()
sys.argv = ["app.py", "--source", video, "--no-gui", "--duration", str(DUR)]
import runpy  # noqa: E402
runpy.run_path(os.path.join(ROOT, "app.py"), run_name="__main__")

c = holder["c"]
depth_error = getattr(c.depth_estimator, "load_error", None)
if depth_error:
    print(f"\n!!! MÔ HÌNH ĐỘ SÂU KHÔNG NẠP ĐƯỢC, SỐ ĐO KHÔNG DÙNG ĐƯỢC: {depth_error}")
print("\n===== NHẬT KÝ =====")
for e in log:
    print(e)
import numpy as np  # noqa: E402
g = np.array([x[1] for x in gaps])
print("\n===== KHOẢNG HỞ GIỮA HAI CẶP VALID =====")
print(f"số cặp {len(g)}, trung vị {np.median(g):.3f}s, p99 {np.percentile(g, 99):.3f}s, max {g.max():.3f}s")
for th in (0.5, 1.0, 1.5, 2.0):
    print(f"  > {th}s: {(g > th).sum()}")
top = sorted(gaps, key=lambda x: -x[1])[:8]
print("lớn nhất:", [(t, round(d, 2), m) for t, d, m in top])
print("sự cố giám sát báo:", problems[:20])
if args.out:
    report = {"mo_ta": __doc__.strip().splitlines()[0], "loi_nap_do_sau": depth_error, "so_cap": len(g),
              "trung_vi_s": float(np.median(g)), "p99_s": float(np.percentile(g, 99)), "max_s": float(g.max()),
              "lon_nhat": [(t, round(d, 3), m) for t, d, m in top],
              "su_co_giam_sat": problems, "nhat_ky": log}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(report, open(args.out, "w"), ensure_ascii=False, indent=1)
    print("saved", args.out)
