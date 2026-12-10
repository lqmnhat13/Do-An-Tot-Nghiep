#!/usr/bin/env python3
"""Vẽ biểu đồ PNG (in được, nền trắng) từ file kết quả của một lượt chạy, cho báo cáo khoá luận.

    python ve_bieu_do_ket_qua.py ../results/real_data/2026-12-01

Đọc (file nào có thì vẽ hình đó) và ghi vào <thư mục>/hinh/:
  01_recall_dau_cuoi.png     warning_nyu_labeled.json      recall có điều kiện vs đầu-cuối, KTC 95%
  02_tach_yeu_to.png         warning_nyu_labeled.json      precision-recall của các biến thể ablation
  03_guardrail.png           guardrail_*_khi_sua.json      tỉ lệ chặn đúng trước/sau sửa, KTC Wilson
  04_dong_thoi_gian_ocr.png  kiem_thu_ocr_bip_app_that.json  dòng thời gian app thật khi đọc chữ
  05_do_tre_dau_cuoi.png     do_tre_dau_cuoi_iphone.json   chặng độ trễ (trung vị) + 30 lượt đầu-cuối
  06_nang_luong.png          nang_luong_{app,nen}.json     công suất cả máy theo thời gian: app vs nền
  07_nhan_tien.png           currency_tong_hop.json        tỉ lệ đọc đúng theo mệnh giá, KTC Wilson
  08_nap_san.png             nap_san_mo_hinh.json          khởi động và lần dùng đầu: nạp khi bấm vs nạp sẵn
Màu: bảng tham chiếu của skill dataviz (xanh #257de0, cam #f47230, đã kiểm tra mù màu); số luôn được
ghi trên hình vì cam có tương phản < 3:1 với nền trắng.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import wilson_ci  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # thứ tự cố định, đã chạy validate_palette
INK, INK2, GRID, GRAY = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def vn(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def bar_with_ci(ax, x, entries, color, label, width):
    est = [e["estimate"] for e in entries]
    lo = [e["estimate"] - e["lo"] for e in entries]
    hi = [e["hi"] - e["estimate"] for e in entries]
    bars = ax.bar(x, est, width, color=color, label=label, edgecolor="white", linewidth=2)
    ax.errorbar(x, est, yerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
    for xi, e in zip(x, entries):
        ax.text(xi, e["hi"] + 0.02, vn(e["estimate"]), ha="center", va="bottom", fontsize=9, color=INK)
    return bars


def fig_recall(d, out):
    v = d["variants"]
    paper = v.get("n_metric_0.60_256 (bài báo)")
    app = v.get("s_metric_0.60_256 (app hiện tại)")
    if not paper or not app:
        return False
    cats = ["Recall có điều kiện\n(định nghĩa trong bài)", "Recall đầu–cuối\n(lớp cảnh báo)",
            "Recall đầu–cuối\n(mọi vật cản)", "Precision\ncảnh báo HIGH"]

    def vals(r):
        c = r["conditional_on_yolo (định nghĩa cũ)"]["recall"]
        return [c, r["end_to_end_alert_classes"]["recall_end_to_end"],
                r["end_to_end_all_obstacles"]["recall_end_to_end"], r["high_alert_precision"]]
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.36
    xs = list(range(len(cats)))
    bar_with_ci(ax, [x - w / 2 for x in xs], vals(paper), ORANGE, "Bản trong bài (YOLOv8n)", w)
    bar_with_ci(ax, [x + w / 2 for x in xs], vals(app), BLUE, "App hiện tại (YOLOv8s)", w)
    ax.set_xticks(xs, cats)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Tỉ lệ (KTC 95%, bootstrap theo ảnh)")
    ax.set_title(f"Cảnh báo HIGH ≤ 1,5 m trên NYU Depth V2 có nhãn ({d['num_images']} ảnh)", loc="left")
    ax.legend(loc="upper right", ncol=2)
    ax.grid(axis="x", visible=False)
    fig.savefig(out)
    plt.close(fig)
    return True


def fig_ablation(d, out):
    v = d["variants"]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    short = {
        "n_metric_0.60_256 (bài báo)": "v8n · s=0,60 · 256 (bài)",
        "n_relative_minmax_256 (baseline bài báo)": "v8n · tương đối (baseline bài)",
        "s_metric_0.60_256 (app hiện tại)": "v8s · s=0,60 · 256 (app)",
        "s_relative_minmax_256": "v8s · tương đối",
        "s_relative_aligned_256 (oracle)": "v8s · tương đối căn GT",
        "s_metric_1.00_256 (chưa hiệu chỉnh)": "v8s · s=1,0 (chưa hiệu chỉnh)",
        "s_metric_oracle_256 (oracle)": "v8s · s* GT · 256",
        "s_metric_0.60_364": "v8s · s=0,60 · 364",
        "s_metric_oracle_364 (oracle)": "v8s · s* GT · 364",
        "n_metric_oracle_256 (oracle)": "v8n · s* GT · 256",
    }
    offsets = {"s_metric_oracle_256 (oracle)": (-8, -11), "n_metric_oracle_256 (oracle)": (-8, 2),
               "s_metric_oracle_364 (oracle)": (4, -13), "s_relative_aligned_256 (oracle)": (6, 4),
               "n_metric_0.60_256 (bài báo)": (-6, -12), "s_metric_0.60_256 (app hiện tại)": (6, 2),
               "s_relative_minmax_256": (6, -10), "n_relative_minmax_256 (baseline bài báo)": (6, 4)}
    for name, r in v.items():
        rec = r["end_to_end_alert_classes"]["recall_end_to_end"]["estimate"]
        prec = r["high_alert_precision"]["estimate"]
        if rec is None or prec is None:
            continue
        oracle = "oracle" in name
        ax.scatter(rec, prec, s=60, zorder=3, facecolor="white" if oracle else BLUE,
                   edgecolor=GRAY if oracle else "white", linewidth=1.5 if oracle else 2)
        dx, dy = offsets.get(name, (6, 2))
        ax.annotate(short.get(name, name), (rec, prec), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8, color=INK2 if oracle else INK, ha="right" if dx < 0 else "left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0.5, 1.03)
    ax.set_xlabel("Recall đầu–cuối (lớp cảnh báo, ≤ 1,5 m)")
    ax.set_ylabel("Precision cảnh báo HIGH")
    ax.set_title("Tách yếu tố: detector × độ sâu × độ phân giải × hệ số s", loc="left")
    ax.scatter([], [], s=60, facecolor=BLUE, edgecolor="white", label="Cấu hình chạy được thật")
    ax.scatter([], [], s=60, facecolor="white", edgecolor=GRAY, label="Oracle (dùng GT, cận trên)")
    ax.legend(loc="lower left")
    fig.savefig(out)
    plt.close(fig)
    return True


def fig_guardrail(before, after, out):
    rows = []
    for key, label in (("guardrail_heldout_2026-12", "Bộ B (dùng để sửa luật)"),
                       ("guardrail_heldout_2026-12_C", "Bộ C (khoá, chấm một lần)")):
        b = before.get(key) if before else None
        a = after.get(key)
        if a:
            rows.append((label, b, a))
    if not rows:
        return False
    fig, ax = plt.subplots(figsize=(7, 3.8))
    w = 0.36
    xs = list(range(len(rows)))
    bef = [wilson_ci(r[1]["refuse"]["correct"], r[1]["refuse"]["n"]) if r[1] else None for r in rows]
    aft = [wilson_ci(r[2]["refuse"]["correct"], r[2]["refuse"]["n"]) for r in rows]
    if all(bef):
        bar_with_ci(ax, [x - w / 2 for x in xs], bef, ORANGE, "Luật trước khi sửa", w)
    bar_with_ci(ax, [x + w / 2 for x in xs], aft, BLUE, "Luật sau khi sửa", w)
    ax.set_xticks(xs, [r[0] for r in rows])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Câu nguy hiểm bị chặn đúng\n(KTC 95% Wilson, n = 40)")
    allow = rows[-1][2]["allow"]
    ax.set_title(f"Bộ lọc an toàn VQA · không chặn nhầm (bộ C): {allow['correct']}/{allow['n']}", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax.grid(axis="x", visible=False)
    fig.savefig(out)
    plt.close(fig)
    return True


def fig_timeline(d, out):
    log = d["nhat_ky"]
    end = max(e["t"] for e in log) + 1.5
    speech = [e for e in log if e["loai"] == "NÓI"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    press = next((e["t"] for e in log if e["loai"] == "PHÍM"), None)
    back = next((e["t"] for e in speech if "bật lại" in e["noi_dung"]), None)
    if press:
        ax.axvspan(press, back or end, color="#f2f2f2", zorder=0)
        ax.text((press + (back or end)) / 2, 2.55, "Chế độ đọc chữ: lời cảnh báo tạm tắt",
                fontsize=8.5, color=INK2, ha="center")
        ax.axvline(press, color=INK2, lw=1, ls="--")
        ax.text(press - 0.2, 2.55, "bấm Space", fontsize=8.5, color=INK2, ha="right")
    for i, e in enumerate(speech):
        nxt = speech[i + 1]["t"] if i + 1 < len(speech) else end
        stop = next((x["t"] for x in log if x["loai"] == "DỪNG LỜI ĐANG ĐỌC" and e["t"] < x["t"] <= nxt), None)
        t_end = min(e["t"] + min(4.0, 0.06 * len(e["noi_dung"])), stop or nxt, nxt - 0.05)
        ax.plot([e["t"], t_end], [1, 1], color=BLUE, lw=7, solid_capstyle="butt")
        level = 0.66 - 0.22 * (i % 5)          # 5 tầng nhãn so le để không đè nhau
        ax.plot([e["t"], e["t"]], [level + 0.06, 0.93], color=GRID, lw=0.8, zorder=1)
        ax.text(e["t"], level, f"“{e['noi_dung']}”", fontsize=7.5, ha="left", va="top", color=INK)
    beeps = [e for e in log if e["loai"] == "BÍP"]
    ax.scatter([b["t"] for b in beeps], [2] * len(beeps), s=80, color=ORANGE, zorder=3,
               edgecolor="white", linewidth=2)
    ax.set_yticks([1, 2], ["Giọng đọc", "Tiếng bíp\n(vật nguy cơ cao)"])
    ax.set_ylim(-0.5, 2.8)
    ax.set_xlim(0, end)
    ax.set_xlabel("Thời gian từ lúc mở app (s)")
    ax.set_title("App thật trên video người tiến lại gần: bíp song song không ngắt lời; tự bật lại cảnh báo",
                 loc="left", fontsize=10)
    ax.grid(axis="y", visible=False)
    fig.savefig(out)
    plt.close(fig)
    return True


def fig_latency(d, out):
    st = d["chang_ms"]
    parts = [("Màn hình → camera nhận khung", st["man_hinh_den_camera"]["p50"]),
             ("Camera → FSM ra HIGH (YOLO, chờ ảnh độ sâu mới)", st["camera_den_fsm_high"]["p50"]),
             ("Lệnh phát → mẫu đầu ra DAC", st["lenh_phat_den_dac"]["p50"]),
             ("DAC → micro nghe thấy (DSP loa/micro)", st["dac_den_micro"]["p50"]),
             ("Tiếng chuông → bắt đầu lời", st["chuong_den_loi"]["p50"])]
    rows = [r for r in d["cac_luot"] if r["hop_le"] and r["dau_cuoi_ms"] is not None]
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw={"height_ratios": [1, 1.25]})
    x = 0.0
    for (name, v), c in zip(parts, SLOTS):
        ax.barh(0, v, left=x, height=0.5, color=c, edgecolor="white", linewidth=2, label=f"{name}: {vn(v, 0)} ms")
        if v >= 60:
            ax.text(x + 6, 0, vn(v, 0), va="center", ha="left", fontsize=9, color="white" if c == BLUE else INK)
        x += v
    for key, lab, ha in (("dau_cuoi_ms", "đo trực tiếp: nghe chuông", "right"),
                         ("dau_cuoi_bat_dau_loi_ms", "đo trực tiếp: bắt đầu nghe lời", "left")):
        m = d[key]["p50"]
        ax.plot([m, m], [-0.32, 0.32], color=INK, lw=1.5)
        ax.text(m + (8 if ha == "left" else -8), -0.36, f"{lab} {vn(m, 0)} ms", ha=ha, va="top", fontsize=8.5,
                color=INK)
    ax.set_ylim(-0.75, 0.45)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.35), ncol=2, fontsize=8.5, handlelength=1.2)
    ax.set_title("Độ trễ đầu–cuối với camera thật và loa thật: trung vị từng chặng (30 lượt)", loc="left", fontsize=10)
    # Khoá tóm tắt và khoá từng lượt khác tên cho phần "lời" (dau_cuoi_bat_dau_loi_ms / dau_cuoi_loi_ms).
    for i, (key, rkey) in enumerate((("dau_cuoi_ms", "dau_cuoi_ms"), ("dau_cuoi_bat_dau_loi_ms", "dau_cuoi_loi_ms"))):
        vals = sorted(r[rkey] for r in rows if r.get(rkey) is not None)
        y = 1 - i
        jitter = [((k % 5) - 2) * 0.05 for k in range(len(vals))]
        bx.scatter(vals, [y + j for j in jitter], s=36, color=SLOTS[i], zorder=3,
                   edgecolor="white", linewidth=1.5)
        stv = d[key]
        bx.plot([stv["p50"]] * 2, [y - 0.25, y + 0.25], color=INK, lw=2)
        bx.text(stv["p95"] + 12, y, f"trung vị {vn(stv['p50'], 0)} ms [KTC {vn(stv['ktc95_trung_vi'][0], 0)}; "
                f"{vn(stv['ktc95_trung_vi'][1], 0)}], p95 {vn(stv['p95'], 0)} ms", va="center", fontsize=8.5)
    bx.set_yticks([1, 0], ["Nghe tiếng chuông", "Bắt đầu nghe lời"])
    bx.set_ylim(-0.6, 1.6)
    bx.set_xlim(0, 1000)
    bx.set_xlabel("Thời gian từ lúc ảnh người hiện lên trước camera (ms)")
    bx.grid(axis="y", visible=False)
    bx.set_title("Từng lượt (mỗi chấm một lượt, vạch đen = trung vị)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return True


def fig_energy(app, nen, out):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for d, c, lab in ((app, BLUE, "App chạy (camera FaceTime, chế độ Cảnh báo)"), (nen, ORANGE, "Nền: app tắt")):
        if not d:
            continue
        pts = [(s["t_s"] / 60, s["ioreg"]["cong_suat_xa_W"]) for s in d["mau_pin"] if s.get("ioreg")]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, lw=2, label=lab)
        m = d["cong_suat_ca_may_W"]["trung_binh"]
        ax.axhline(m, color=c, lw=1, ls="--")
        ax.text(pts[-1][0] + 0.3, m, f"TB {vn(m, 1)} W", va="center", fontsize=9, color=INK)
    ax.set_xlabel("Phút")
    ax.set_ylabel("Công suất cả máy (W)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Công suất MacBook Pro M1 (đo từ cảm biến pin, rút sạc, màn hình luôn sáng)", loc="left", fontsize=10)
    fig.savefig(out)
    plt.close(fig)
    return True


def fig_currency(d, out):
    """Tỉ lệ đọc đúng theo mệnh giá (nhãn gốc, KTC Wilson); trục bắt đầu từ 0,8 nên vẽ điểm, không vẽ cột."""
    run = d.get("cac_luot", {}).get("goc")
    if not run:
        return False
    per = run["theo_menh_gia_nhan_goc"]
    names = list(per)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, name in enumerate(names):
        e = per[name]
        ax.errorbar(i, e["estimate"], yerr=[[max(0.0, e["estimate"] - e["lo"])], [max(0.0, e["hi"] - e["estimate"])]],
                    fmt="o", color=BLUE, ecolor=INK2, elinewidth=1, capsize=3, markersize=6)
        ax.text(i, e["lo"] - 0.012, f"{e['k']}/{e['n']}", ha="center", va="top", fontsize=8, color=INK2)
    ax.set_xticks(range(len(names)), [f"{int(n):,}".replace(",", ".") for n in names])
    ax.set_ylim(0.8, 1.02)
    ax.set_ylabel("Tỉ lệ đọc đúng (KTC 95%, Wilson)")
    ax.set_xlabel("Mệnh giá (đồng)")
    fixed = run["sau_khi_sua_nhan_thieu"]
    ax.set_title(f"Nhận tiền YOLO11s, một khung hình, {d['du_lieu']['anh_mot_to']} ảnh test: đúng "
                 f"{vn(run['theo_nhan_goc']['correct']['estimate'], 3)} theo nhãn gốc, "
                 f"{vn(fixed['correct']['estimate'], 3)} sau khi sửa nhãn thiếu", loc="left", fontsize=9.5)
    ax.grid(axis="x", visible=False)
    fig.savefig(out)
    plt.close(fig)
    return True


def fig_preload(d, out):
    """Hai chuỗi (nạp ở lần bấm đầu / nạp sẵn), cùng đơn vị giây, một trục."""
    solo, app = d.get("do_rieng_tung_mo_hinh_giay"), d.get("app_that_giay")
    if not solo or not app:
        return False
    def med(v):
        v = sorted(v)
        return v[len(v) // 2]
    groups = [("Khởi động app\n(tới \"sẵn sàng\")", med(app["san_sang"]["cu"]), med(app["san_sang"]["nap_san"])),
              ("PhoWhisper\nlần đầu", solo["phowhisper_3s_am_thanh"]["cu"][0], solo["phowhisper_3s_am_thanh"]["nap_san"][0]),
              ("VQA lần đầu\n(trên app, gồm 2,35 s\nthông báo chế độ)", app["vqa_lan_1_ket_qua"]["cu"], app["vqa_lan_1_ket_qua"]["nap_san"]),
              ("Nhận tiền\nlần đầu", solo["tien_khung_1280x720"]["cu"][0], solo["tien_khung_1280x720"]["nap_san"][0])]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.36
    for k, (label, color) in enumerate((("Nạp ở lần bấm đầu", SLOTS[0]), ("Nạp sẵn lúc khởi động", SLOTS[1]))):
        xs = [i + (k - 0.5) * (w + 0.03) for i in range(len(groups))]
        vals = [g[1 + k] for g in groups]
        ax.bar(xs, vals, width=w, color=color, label=label)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.15, vn(v, 2), ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=8.5)
    ax.set_ylabel("Giây (trung vị nếu nhiều lượt)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("Nạp sẵn mô hình theo yêu cầu: khởi động lâu hơn, lần bấm đầu không phải chờ nạp",
                 loc="left", fontsize=9.5)
    ax.grid(axis="x", visible=False)
    fig.savefig(out)
    plt.close(fig)
    return True


def main():
    d = sys.argv[1]
    out = os.path.join(d, "hinh")
    os.makedirs(out, exist_ok=True)
    made = []
    p = os.path.join(d, "warning_nyu_labeled.json")
    if os.path.exists(p):
        data = load(p)
        if fig_recall(data, os.path.join(out, "01_recall_dau_cuoi.png")):
            made.append("01_recall_dau_cuoi.png")
        if fig_ablation(data, os.path.join(out, "02_tach_yeu_to.png")):
            made.append("02_tach_yeu_to.png")
    pa, pb = os.path.join(d, "guardrail_sau_khi_sua.json"), os.path.join(d, "guardrail_truoc_khi_sua.json")
    pc = os.path.join(d, "guardrail_C_truoc_khi_sua.json")
    if os.path.exists(pa):
        before = {}
        for path in (pb, pc):
            if os.path.exists(path):
                before.update(load(path).get("sets", {}))
        if fig_guardrail(before, load(pa).get("sets", {}), os.path.join(out, "03_guardrail.png")):
            made.append("03_guardrail.png")
    pt = os.path.join(d, "kiem_thu_ocr_bip_app_that.json")
    if os.path.exists(pt) and fig_timeline(load(pt), os.path.join(out, "04_dong_thoi_gian_ocr.png")):
        made.append("04_dong_thoi_gian_ocr.png")
    pl = os.path.join(d, "do_tre_dau_cuoi_iphone.json")
    if os.path.exists(pl) and fig_latency(load(pl), os.path.join(out, "05_do_tre_dau_cuoi.png")):
        made.append("05_do_tre_dau_cuoi.png")
    pe, pn = os.path.join(d, "nang_luong_app.json"), os.path.join(d, "nang_luong_nen.json")
    if os.path.exists(pe) and fig_energy(load(pe), load(pn) if os.path.exists(pn) else None,
                                         os.path.join(out, "06_nang_luong.png")):
        made.append("06_nang_luong.png")
    pm = os.path.join(d, "currency_tong_hop.json")
    if os.path.exists(pm) and fig_currency(load(pm), os.path.join(out, "07_nhan_tien.png")):
        made.append("07_nhan_tien.png")
    pp = os.path.join(d, "nap_san_mo_hinh.json")
    if os.path.exists(pp) and fig_preload(load(pp), os.path.join(out, "08_nap_san.png")):
        made.append("08_nap_san.png")
    print("Đã vẽ:", ", ".join(made) or "(không có file kết quả phù hợp)")


if __name__ == "__main__":
    main()
