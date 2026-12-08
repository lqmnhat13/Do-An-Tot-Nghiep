"""Vẽ sơ đồ kiến trúc hệ thống (hình dùng cho README và khoá luận).

Chạy: python docs/ve_so_do_kien_truc.py
Kết quả: docs/architecture-flow.png (300 dpi) và docs/architecture-flow.pdf (vector, chèn vào Word/LaTeX).
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["pdf.fonttype"] = 42  # nhúng font TrueType để chữ tiếng Việt hiển thị đúng trong PDF

OUT = Path(__file__).resolve().parent
W, H = 2.2, 0.66  # kích thước khối
INK = "#222222"
FILL = {"io": "#eeeeee", "cont": "#dde7f0", "dem": "#f6e8d8"}

fig, ax = plt.subplots(figsize=(17.5, 7.6))
ax.set_xlim(-0.2, 17.8)
ax.set_ylim(-0.25, 6.85)
ax.axis("off")


def lane(y0, y1, title, bottom=False):
    ax.add_patch(Rectangle((-0.1, y0), 17.8, y1 - y0, facecolor="#fafafa",
                           edgecolor="#9a9a9a", lw=0.8, ls=(0, (4, 3)), zorder=0))
    ax.text(0.0, y0 + 0.12 if bottom else y1 - 0.12, title, ha="left",
            va="bottom" if bottom else "top", fontsize=12.5, fontweight="bold", color="#333333")


class Box:
    def __init__(self, x, y, name, detail, kind):
        self.x, self.y = x, y
        ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H,
                                    boxstyle="round,pad=0,rounding_size=0.06",
                                    facecolor=FILL[kind], edgecolor=INK, lw=0.9, zorder=2))
        ax.text(x, y + 0.11, name, ha="center", va="center", fontsize=11.5,
                fontweight="bold", color=INK, zorder=3)
        ax.text(x, y - 0.15, detail, ha="center", va="center", fontsize=9.5,
                style="italic", color="#333333", zorder=3)

    L = property(lambda s: (s.x - W / 2, s.y))
    R = property(lambda s: (s.x + W / 2, s.y))
    T = property(lambda s: (s.x, s.y + H / 2))
    B = property(lambda s: (s.x, s.y - H / 2))


STYLE = {"cont": "-", "dem": (0, (5, 3)), "mon": (0, (1, 2))}


def arrow(points, kind="cont", label=None, label_at=0, label_pos=(0, 0.1)):
    ls = STYLE[kind]
    xs, ys = zip(*points)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=INK, lw=1.0, ls=ls,
            zorder=1, solid_capstyle="butt")
    (xa, ya), (xb, yb) = points[-2], points[-1]
    d = max(abs(xb - xa), abs(yb - ya)) or 1.0
    tail = (xb - 0.02 * (xb - xa) / d, yb - 0.02 * (yb - ya) / d)
    ax.annotate("", xy=points[-1], xytext=tail, zorder=1,
                arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22",
                                color=INK, lw=1.0, shrinkA=0, shrinkB=0))
    if label:
        (x0, y0), (x1, y1) = points[label_at], points[label_at + 1]
        ax.text((x0 + x1) / 2 + label_pos[0], (y0 + y1) / 2 + label_pos[1], label,
                ha="center", va="bottom", fontsize=9.5, style="italic", color="#333333")


# ---- Làn trên: luồng cảnh báo vật cản, chạy liên tục ở mọi chế độ ----
lane(3.7, 6.75, "(A) Luồng cảnh báo vật cản: chạy liên tục ở mọi chế độ")
cam = Box(1.2, 4.85, "Camera", "webcam / iPhone, 1280×720", "io")
buf = Box(3.75, 4.85, "Bộ đệm drop-oldest", "2 bộ đệm, ảnh 640×480", "io")
det = Box(6.3, 5.55, "Phát hiện + theo vết", "YOLOv8s + ByteTrack", "cont")
dep = Box(6.3, 4.15, "Ước lượng độ sâu", "Depth Anything V2 (mét)", "cont")
syn = Box(8.85, 4.85, "Đồng bộ", "kiểm tra độ lệch, tuổi dữ liệu", "cont")
fsm = Box(11.4, 4.85, "Đánh giá rủi ro", "hành lang + Risk FSM", "cont")
agg = Box(13.95, 4.85, "Gom cảnh báo", "chỉ mức HIGH, cooldown", "cont")
hm = Box(11.4, 4.08, "Giám sát sức khoẻ", "mất camera / độ sâu", "cont")
hud = Box(13.95, 6.05, "HUD", "hiển thị cho người hỗ trợ", "io")

# ---- Làn dưới: tác vụ theo yêu cầu ----
lane(-0.15, 3.15, "(B) Tác vụ theo yêu cầu: chỉ chạy khi người dùng bấm phím", bottom=True)
key = Box(1.2, 1.45, "Phím người dùng", "Space / Q / M", "io")
mic = Box(3.75, 1.45, "Micro", "thu đến khi im lặng 1,2 s", "io")
stt = Box(6.3, 1.45, "Nhận dạng giọng nói", "PhoWhisper-small", "dem")
snap = Box(6.3, 2.55, "Ảnh mới nhất", "tiền: khung đầy đủ, ≤ 4 khung", "dem")
ocr = Box(11.4, 2.55, "Đọc chữ (OCR)", "Apple Vision / EasyOCR", "dem")
vqa = Box(11.4, 1.45, "Hỏi đáp hình ảnh", "guardrail + Qwen2.5-VL-3B", "dem")
cur = Box(11.4, 0.4, "Nhận diện tiền", "YOLO11s, 9 mệnh giá", "dem")

# ---- Đầu ra chung (nằm giữa hai làn) ----
aud = Box(16.45, 3.45, "Điều phối âm thanh", "hàng đợi ưu tiên, TTS", "io")

# Luồng liên tục
arrow([cam.R, buf.L])
arrow([buf.R, (5.0, buf.y), (5.0, det.y), det.L])
arrow([buf.R, (5.0, buf.y), (5.0, dep.y), dep.L])
arrow([det.R, (7.6, det.y), (7.6, syn.y + 0.12), (syn.x - W / 2, syn.y + 0.12)])
arrow([dep.R, (7.6, dep.y), (7.6, syn.y - 0.12), (syn.x - W / 2, syn.y - 0.12)])
arrow([syn.R, fsm.L])
arrow([fsm.R, agg.L])
arrow([agg.R, (aud.x, agg.y), aud.T], label="HIGH", label_at=0, label_pos=(0.35, 0.04))
arrow([syn.B, (syn.x, hm.y), hm.L], kind="mon")
arrow([hm.R, (14.9, hm.y), (14.9, aud.y + 0.15), (aud.x - W / 2, aud.y + 0.15)], kind="mon")
arrow([fsm.T, (fsm.x, hud.y), hud.L], kind="mon")

# Luồng theo yêu cầu
arrow([key.R, mic.L], kind="dem", label="Q")
arrow([mic.R, stt.L], kind="dem")
arrow([stt.R, vqa.L], kind="dem", label="câu hỏi", label_pos=(-1.05, 0.03))
arrow([key.T, (key.x, snap.y), snap.L], kind="dem", label="Space / Q / M",
      label_at=1, label_pos=(0.0, 0.04))
arrow([(cam.x + 0.5, cam.y - H / 2), (cam.x + 0.5, 3.45), (snap.x, 3.45), snap.T], kind="dem",
      label="khung hình", label_at=1, label_pos=(0.0, 0.02))
arrow([snap.R, ocr.L], kind="dem")
arrow([snap.R, (8.85, snap.y), (8.85, vqa.y + 0.15), (vqa.x - W / 2, vqa.y + 0.15)], kind="dem")
arrow([snap.R, (8.85, snap.y), (8.85, cur.y), cur.L], kind="dem")
BUS = 13.6
for b in (ocr, vqa, cur):
    ax.plot([b.x + W / 2, BUS], [b.y, b.y], color=INK, lw=1.0, ls=STYLE["dem"], zorder=1)
ax.plot([BUS, BUS], [cur.y, aud.y - 0.1], color=INK, lw=1.0, ls=STYLE["dem"], zorder=1)
arrow([(BUS, aud.y - 0.1), (aud.x - W / 2, aud.y - 0.1)], kind="dem", label="kết quả",
      label_pos=(0.0, 0.03))

# Chú giải
lx, ly = 0.15, -0.55
for i, (kind, text) in enumerate((("cont", "luồng liên tục"),
                                  ("dem", "theo yêu cầu người dùng"),
                                  ("mon", "giám sát / hiển thị"))):
    x0 = lx + i * 3.6
    arrow([(x0, ly), (x0 + 0.7, ly)], kind=kind)
    ax.text(x0 + 0.85, ly, text, va="center", fontsize=10.5, color=INK)
for i, (kind, text) in enumerate((("io", "vào / ra"), ("cont", "xử lý liên tục"),
                                  ("dem", "xử lý theo yêu cầu"))):
    x0 = 11.6 + i * 2.0
    ax.add_patch(Rectangle((x0, ly - 0.12), 0.32, 0.24, facecolor=FILL[kind],
                           edgecolor=INK, lw=0.8))
    ax.text(x0 + 0.42, ly, text, va="center", fontsize=10.5, color=INK)
ax.set_ylim(-0.8, 6.85)

for ext in ("png", "pdf"):
    fig.savefig(OUT / f"architecture-flow.{ext}", dpi=300, bbox_inches="tight",
                pad_inches=0.05, facecolor="white")
print("Đã lưu", OUT / "architecture-flow.png", "và .pdf")
