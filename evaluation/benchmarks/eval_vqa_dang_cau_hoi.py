"""So sánh cách viết câu hỏi (chữ thường/không dấu hỏi/từ đệm) trên cùng ảnh, gọi thẳng backend MLX.

Chạy: python evaluation/benchmarks/eval_vqa_dang_cau_hoi.py <thư_mục> "anh1,anh2" "câu 1|Câu 2?"
"""
import sys, os, glob, cv2, yaml
sys.path.insert(0, os.getcwd())
from src.vqa.backend import create_vqa_backend
S = sys.argv[1]
v = yaml.safe_load(open("configs/model_config.yaml"))["vqa"]
b = create_vqa_backend("mlx_vlm", device="mps", caption_model_name="", translation_model_name="", lazy_load=True, mlx_vlm_config=v["mlx_vlm"])
def prep(p):
    im = cv2.imread(p); h, w = im.shape[:2]
    if abs(w / h - 4 / 3) > .01:
        nw = int(h * 4 / 3); x = (w - nw) // 2; im = im[:, x:x + nw]
    return cv2.resize(im, (640, 480))
names = sys.argv[2].split(",")
qs = sys.argv[3].split("|")
tally = {q: 0 for q in qs}
for n in names:
    im = prep(f"{S}/anh/{n}.jpg")
    line = [n[:28].ljust(28)]
    for q in qs:
        try: a = b.answer(im, q)
        except Exception as e: a = "LỖI " + str(e)[:30]
        if a.startswith("Không xác định"): tally[q] += 1
        line.append(f"[{q}] {a}")
    print(" | ".join(line), flush=True)
print("Số lần 'Không xác định':", tally)
