"""Khung tối có làm mô hình độ sâu báo "vật cản gần" giả không, và từ độ sáng nào?

Chạy: python evaluation/benchmarks/thu_khung_toi_nyu.py --mat ... --splits ... --out <thư mục>/khung_toi_nyu.json
(cần h5py: PYTHONPATH=$W/pyfix). Lấy ảnh test NYU, làm tối theo hệ số k (kèm nhiễu cảm biến giả lập), chạy Depth Anything V2
Metric (cấu hình app) và kiểm tra luật "vật cản chung" (vùng < near_distance_m chiếm >= min_area_ratio
hành lang, bỏ dải đáy). Báo giả = luật kích hoạt trên ảnh tối nhưng KHÔNG kích hoạt theo Kinect (GT).
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "evaluation/benchmarks")]
os.chdir(ROOT)
import argparse  # noqa: E402
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--mat", required=True)
ap.add_argument("--splits", required=True)
ap.add_argument("--so-anh", type=int, default=120)
ap.add_argument("--out", required=True)
args = ap.parse_args()

from common import build_depth, load_configs, make_packet  # noqa: E402
from eval_warning_nyu_labeled import iter_labeled  # noqa: E402
from src.fusion.generic_obstacle import build_generic_obstacle_detector  # noqa: E402
from src.fusion.walking_corridor import WalkingCorridor  # noqa: E402

N = args.so_anh
cfg = load_configs()
depth = build_depth(cfg, device="mps")
wc = cfg["fusion"]["walking_corridor"]
corridor = WalkingCorridor(**{k: wc[k] for k in ("center_x", "top_y", "top_width", "bottom_width")})
det = build_generic_obstacle_detector(cfg["fusion"], corridor)
KS = [1.0, 0.5, 0.3, 0.2, 0.12, 0.08, 0.05, 0.03]
rng = np.random.default_rng(0)
res = {k: {"luma": [], "fire": 0, "fp": 0, "gt_fire": 0, "med_shift": []} for k in KS}
for idx, (_, _, bgr, gt, *_rest) in enumerate(iter_labeled(args.mat, args.splits, N)):
    h, w = gt.shape
    gmask = det._corridor_mask(w, h) & (gt > 0.1)
    gt_fire = gmask.sum() > 0 and (gt[gmask] < det.near_distance_m).mean() >= det.min_area_ratio
    base_med = None
    for k in KS:
        img = bgr.astype(np.float32) * k
        if k < 1.0:  # nhiễu đọc + nhiễu hạt, tăng tương đối khi tối (camera tự tăng gain)
            img = img + rng.normal(0, 2.0, img.shape) + rng.normal(0, 1, img.shape) * np.sqrt(np.maximum(img, 0))
        img = np.clip(img, 0, 255).astype(np.uint8)
        y = 0.114 * img[..., 0] + 0.587 * img[..., 1] + 0.299 * img[..., 2]
        dm = depth.estimate(make_packet(img, idx))
        r = res[k]
        r["luma"].append(float(y.mean()))
        fire = det.find(dm, []) is not None
        r["fire"] += fire
        r["gt_fire"] += gt_fire
        r["fp"] += fire and not gt_fire
        m = det._corridor_mask(dm.shape[1], dm.shape[0]) & dm.valid_mask
        med = float(np.median(dm.values[m]))
        if k == 1.0:
            base_med = med
        r["med_shift"].append(med / base_med)
    if idx % 20 == 0:
        print("ảnh", idx, flush=True)

out = []
for k in KS:
    r = res[k]
    row = {"k": k, "do_sang_tb": round(float(np.mean(r["luma"])), 1),
           "do_sang_p10_p90": [round(float(np.percentile(r["luma"], p)), 1) for p in (10, 90)],
           "kich_hoat": r["fire"], "bao_gia": r["fp"], "anh_gt_khong_gan": int(N - res[1.0]["gt_fire"]),
           "ti_le_do_sau_hanh_lang_so_voi_goc": round(float(np.median(r["med_shift"])), 2)}
    out.append(row)
    print(row)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
json.dump({"mo_ta": __doc__.strip(), "so_anh": N, "ket_qua": out}, open(args.out, "w"),
          ensure_ascii=False, indent=1)
print("saved", args.out)
