#!/usr/bin/env python3
"""Đo năng lượng khi chạy app trên MacBook (pin, công suất CPU/GPU/ANE).

Phản biện SSRC 444 (phiếu A, ý 7): nêu rõ cấu hình phần cứng đích và tính khả thi về năng lượng.

Cách đo (rút sạc, độ sáng màn hình cố định, tắt app khác):
  1. Cửa sổ 1:  python app.py --source 0 --no-gui
  2. (Tuỳ chọn, cần mật khẩu admin) Cửa sổ 2:
       sudo powermetrics --samplers cpu_power,gpu_power,ane_power -i 1000 -o /tmp/pm.txt
  3. Cửa sổ 3:  python scripts/do_nang_luong.py --phut 30 --powermetrics-log /tmp/pm.txt \
                    --out evaluation/results/nang_luong.json
     Nên đo thêm một lượt "nền" (app tắt, cùng điều kiện) với --nhan nen để trừ phần tiêu thụ nền.

Kết quả: % pin tụt mỗi giờ -> ước lượng thời gian chạy từ 100% pin; công suất trung bình
(CPU+GPU+ANE, mW) nếu có log powermetrics. Không cần quyền admin cho phần % pin (pmset).
"""
import argparse
import json
import os
import re
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMBINED = re.compile(r"Combined Power \(CPU \+ GPU \+ ANE\):\s*([\d.]+)\s*mW")
PARTS = {k: re.compile(rf"^{k} Power:\s*([\d.]+)\s*mW", re.M) for k in ("CPU", "GPU", "ANE")}


def battery():
    """(phần trăm, đang sạc?) từ `pmset -g batt`; None nếu không đọc được (máy để bàn)."""
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return None, None
    m = re.search(r"(\d+)%;\s*([a-zA-Z ]+);", out)
    if not m:
        return None, None
    state = m.group(2).strip().lower()
    return int(m.group(1)), state not in ("discharging",)


def parse_powermetrics(path):
    if not path or not os.path.exists(path):
        return None
    text = open(path, encoding="utf-8", errors="ignore").read()
    combined = [float(x) for x in COMBINED.findall(text)]
    res = {"so_mau": len(combined)}
    if combined:
        combined.sort()
        res["tong_mW"] = {"trung_binh": sum(combined) / len(combined), "trung_vi": combined[len(combined) // 2],
                          "p95": combined[int(0.95 * (len(combined) - 1))]}
    for name, rx in PARTS.items():
        vals = [float(x) for x in rx.findall(text)]
        if vals:
            res[f"{name}_mW_trung_binh"] = sum(vals) / len(vals)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phut", type=float, default=30.0)
    ap.add_argument("--chu-ky", type=float, default=30.0, help="Giây giữa hai lần đọc pin")
    ap.add_argument("--powermetrics-log", default=None)
    ap.add_argument("--nhan", default="app", help="'app' hoặc 'nen' (đo khi app tắt)")
    ap.add_argument("--may", default="MacBook Pro 13 inch M1 16 GB (MacBookPro17,1)", help="Ghi cấu hình máy vào kết quả")
    ap.add_argument("--khoi-luong-kg", type=float, default=None, help="Khối lượng thiết bị mang theo")
    ap.add_argument("--out", default=os.path.join(ROOT, "evaluation", "results", "nang_luong.json"))
    args = ap.parse_args()

    samples = []
    t0 = time.monotonic()
    end = t0 + args.phut * 60
    while True:
        pct, charging = battery()
        samples.append({"t_s": time.monotonic() - t0, "pin_phan_tram": pct, "dang_sac": charging})
        print(f"t={samples[-1]['t_s']:.0f}s pin={pct}% sạc={charging}", flush=True)
        if time.monotonic() >= end:
            break
        time.sleep(min(args.chu_ky, max(0.0, end - time.monotonic())))

    valid = [s for s in samples if s["pin_phan_tram"] is not None]
    report = {"nhan": args.nhan, "may": args.may, "khoi_luong_kg": args.khoi_luong_kg,
              "thoi_gian_phut": samples[-1]["t_s"] / 60, "mau_pin": samples}
    if any(s["dang_sac"] for s in valid):
        report["canh_bao"] = "Máy đang cắm sạc trong lúc đo: % pin không phản ánh tiêu thụ. Rút sạc rồi đo lại."
    if len(valid) >= 2 and valid[-1]["t_s"] > 0:
        drop = valid[0]["pin_phan_tram"] - valid[-1]["pin_phan_tram"]
        per_hour = drop / (valid[-1]["t_s"] / 3600)
        report["pin_tut_phan_tram_moi_gio"] = per_hour
        report["uoc_luong_gio_chay_tu_100"] = (100 / per_hour) if per_hour > 0 else None
        report["ghi_chu_do_phan_giai"] = "pmset chỉ cho % nguyên: đo ≥ 30 phút để sai số < 2 %/giờ."
    pm = parse_powermetrics(args.powermetrics_log)
    if pm:
        report["powermetrics"] = pm
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "mau_pin"}, ensure_ascii=False, indent=1))
    print("saved", args.out)


if __name__ == "__main__":
    main()
