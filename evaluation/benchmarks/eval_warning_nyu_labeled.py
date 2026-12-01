#!/usr/bin/env python3
"""Recall cảnh báo HIGH ĐẦU-CUỐI trên NYU Depth V2 có nhãn vật + bảng tách yếu tố (ablation).

Phản biện SSRC 444, phiếu A:
- ý 5: recall cũ (0,72) chỉ tính trên vật YOLO đã phát hiện -> cần recall trên TOÀN BỘ vật trong
  hành lang theo nhãn NYU (vật YOLO bỏ sót cũng là lỗi của hệ thống); cân nhắc YOLOv8s.
- mục 3: chưa tách ảnh hưởng của mô hình, độ phân giải và hệ số hiệu chỉnh; baseline tương đối yếu.

Dữ liệu: nyu_depth_v2_labeled.mat (1449 ảnh có nhãn lớp + mã vật theo pixel) và splits.mat (654 ảnh
test chuẩn, cùng ảnh với bộ NYU test đã dùng trong eval_depth_warning_nyu.py):
  http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat   (~2,97 GB)
  http://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat
Cần h5py (file .mat v7.3); setup_data.sh cài vào WORKDIR/pyfix, không sửa env conda.

Định nghĩa (khoảng cách thật = Kinect "depths" của NYU, chỉ trong Eigen crop):
- Vật thật (GT) = một cặp (lớp, mã vật) có ≥ --min-pixels pixel. Hai nhóm:
  * "alert": lớp NYU tương ứng một lớp alert_classes của app (ghế, bàn, sofa, giường, người...);
  * "obstacle": nhóm rộng hơn gồm cả vật cản mà YOLO/COCO không có lớp (tủ, kệ, thùng, cửa...).
- Trong hành lang: bbox của mask giao hình thang hành lang ≥ min_overlap_ratio (đúng luật của app).
- Khoảng cách vật = phân vị 20 độ sâu thật trên mask (phần gần của vật). "Gần" = ≤ 1,5 m (ngưỡng HIGH).
- Hệ thống cảnh báo được vật đó nếu có một đánh giá HIGH (vật YOLO hoặc "vật cản" chung) mà vùng của
  nó phủ ≥ --match-frac mask vật, hoặc ≥ 50% vùng đó nằm trên mask. Không xét đúng tên lớp: người dùng
  vẫn được cảnh báo dù YOLO gọi sai tên.
- Recall đầu-cuối = số vật gần được cảnh báo / số vật gần. Tách lỗi: YOLO không phát hiện (không
  detection nào khớp) / phát hiện nhưng không lên HIGH (độ sâu/luật nguy cơ).
- Precision của cảnh báo HIGH: mỗi đánh giá HIGH đúng nếu khoảng cách thật (phân vị 20 GT trong bbox đã
  co viền, như eval_depth_warning_nyu.py) ≤ ngưỡng. Recall có điều kiện cũ cũng được tính lại để đối chiếu.
- Khoảng tin cậy 95%: bootstrap theo ảnh (stats.py).

Biến thể (--variants): detector × độ sâu. Biến thể "oracle" dùng GT để căn tỉ lệ -> chỉ là CẬN TRÊN tham
khảo, hệ thống thật không làm được.

Chạy: python eval_warning_nyu_labeled.py --mat .../nyu_depth_v2_labeled.mat --splits .../splits.mat
"""

import argparse
import dataclasses
import json
import os
import time
from collections import Counter, defaultdict

import numpy as np

from stats import cluster_bootstrap_pr
from common import (build_depth, build_detector, build_risk_stack, load_configs, make_packet,
                    save_json, summarize)

EIGEN_CROP = (slice(45, 471), slice(41, 601))
MIN_D, MAX_D = 1e-3, 10.0

# Lớp NYU (tên trong names của file .mat, chữ thường) -> lớp COCO trong alert_classes của app.
NYU_TO_ALERT = {
    "chair": "chair", "office chair": "chair", "rocking chair": "chair", "stool": "chair",
    "sofa": "couch", "couch": "couch", "sofa chair": "couch", "loveseat": "couch",
    "table": "dining table", "dining table": "dining table", "desk": "dining table",
    "coffee table": "dining table", "side table": "dining table", "end table": "dining table",
    "bed": "bed", "person": "person", "toilet": "toilet", "sink": "sink",
    "refrigerator": "refrigerator", "refridgerator": "refrigerator", "television": "tv", "tv": "tv", "monitor": "tv",
    "laptop": "laptop", "cat": "cat", "dog": "dog",
}
# Vật cản thêm (không có lớp COCO tương ứng) - người đi bộ có thể va vào.
NYU_EXTRA_OBSTACLES = {
    # Đồ đạc/vật đứng trên sàn mà người đi bộ có thể va vào. Không tính đồ mềm hay nằm trên đồ khác
    # (gối, chăn, quần áo, khăn, đèn bàn, máy tính...) và không tính tường/sàn/trần/cửa sổ/tranh.
    "cabinet", "dresser", "night stand", "bookshelf", "shelves", "box", "counter", "door", "column",
    "garbage bin", "basket", "laundry basket", "bag", "backpack", "suitcase", "ottoman", "chest",
    "stand", "tv stand", "printer", "bicycle", "stroller", "ladder", "piano", "bench", "ironing board",
    "drying rack", "stove", "oven", "washing machine", "dishwasher", "bathtub", "bucket", "crib", "cart",
    "radiator", "toilet", "refridgerator", "plant", "container",
}

# Biến thể: (tên, trọng số detector, kiểu độ sâu, kích thước suy luận, hệ số).
#   depth kind: "metric" (Metric-Indoor × scale), "metric_oracle" (× s* theo GT từng ảnh),
#   "relative_minmax" (bản tương đối gốc, chuẩn hoá theo frame), "relative_aligned" (tương đối căn
#   scale+shift theo GT từng ảnh rồi đổi ra mét - cận trên của hướng tương đối).
VARIANTS = {
    "n_metric_0.60_256 (bài báo)": ("yolov8n", "metric", 256, 0.60),
    "n_relative_minmax_256 (baseline bài báo)": ("yolov8n", "relative_minmax", 256, None),
    "s_metric_0.60_256 (app hiện tại)": ("yolov8s", "metric", 256, 0.60),
    "s_relative_minmax_256": ("yolov8s", "relative_minmax", 256, None),
    "s_relative_aligned_256 (oracle)": ("yolov8s", "relative_aligned", 256, None),
    "s_metric_1.00_256 (chưa hiệu chỉnh)": ("yolov8s", "metric", 256, 1.0),
    "s_metric_oracle_256 (oracle)": ("yolov8s", "metric_oracle", 256, None),
    "s_metric_0.60_364": ("yolov8s", "metric", 364, 0.60),
    "s_metric_oracle_364 (oracle)": ("yolov8s", "metric_oracle", 364, None),
    "n_metric_oracle_256 (oracle)": ("yolov8n", "metric_oracle", 256, None),
}


def load_names(f):
    refs = f["names"]
    out = []
    for i in range(refs.shape[1] if refs.shape[0] == 1 else refs.shape[0]):
        ref = refs[0][i] if refs.shape[0] == 1 else refs[i][0]
        out.append("".join(chr(int(c)) for c in np.array(f[ref]).ravel()).strip().lower())
    return out  # nhãn k (1-based) -> out[k-1]


def iter_labeled(mat_path, splits_path, limit):
    import h5py
    import scipy.io
    test_idx = scipy.io.loadmat(splits_path)["testNdxs"].ravel().astype(int) - 1
    with h5py.File(mat_path, "r") as f:
        names = load_names(f)
        for k, i in enumerate(test_idx):
            if limit and k >= limit:
                return
            rgb = np.array(f["images"][i]).transpose(2, 1, 0)          # (H, W, 3) RGB
            depth = np.array(f["depths"][i]).transpose(1, 0).astype(np.float32)
            labels = np.array(f["labels"][i]).transpose(1, 0)
            inst = np.array(f["instances"][i]).transpose(1, 0)
            yield k, int(i), np.ascontiguousarray(rgb[:, :, ::-1]), depth, labels, inst, names


def gt_objects(depth, labels, inst, names, corridor, alert_classes, min_pixels):
    """Các vật thật trong hành lang: dict(mask, bbox, class, group, gt_dist_m)."""
    from src.contracts.detection import BoundingBox
    h, w = depth.shape
    crop = np.zeros((h, w), bool)
    crop[EIGEN_CROP] = True
    valid = crop & (depth > MIN_D) & (depth < MAX_D)
    out = []
    pairs = np.unique(np.stack([labels.ravel(), inst.ravel()], 1), axis=0)
    for lab, ins in pairs:
        if lab == 0:
            continue
        name = names[lab - 1] if lab - 1 < len(names) else f"#{lab}"
        alert_cls = NYU_TO_ALERT.get(name)
        if alert_cls is not None and alert_cls in alert_classes:
            group = "alert"
        elif name in NYU_EXTRA_OBSTACLES or alert_cls is not None:
            group = "obstacle_only"
        else:
            continue
        mask = (labels == lab) & (inst == ins)
        if mask.sum() < min_pixels:
            continue
        ys, xs = np.nonzero(mask)
        bbox = BoundingBox(float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
        ov = corridor.overlap_ratio(bbox, w, h)
        if ov is None or ov < corridor.min_overlap_ratio:
            continue
        g = depth[mask & valid]
        if g.size < 30:
            continue
        out.append({"nyu_class": name, "alert_class": alert_cls, "group": group, "mask": mask,
                    "bbox": bbox, "gt_dist_m": float(np.percentile(g, 20)), "pixels": int(mask.sum())})
    return out


def box_mask_stats(bbox, mask):
    """(tỉ lệ mask nằm trong bbox, tỉ lệ bbox nằm trên mask)."""
    h, w = mask.shape
    x1, y1 = max(0, int(bbox.xmin)), max(0, int(bbox.ymin))
    x2, y2 = min(w, int(np.ceil(bbox.xmax))), min(h, int(np.ceil(bbox.ymax)))
    if x2 <= x1 or y2 <= y1:
        return 0.0, 0.0
    inside = mask[y1:y2, x1:x2].sum()
    return inside / max(1, mask.sum()), inside / float((y2 - y1) * (x2 - x1))


def matches(bbox, obj, match_frac):
    cover, purity = box_mask_stats(bbox, obj["mask"])
    return cover >= match_frac or purity >= 0.5


def eroded_gt_dist(bbox, depth, erosion):
    h, w = depth.shape
    px, py = bbox.width * erosion, bbox.height * erosion
    x1, y1 = int(max(0, bbox.xmin + px)), int(max(0, bbox.ymin + py))
    x2, y2 = int(min(w, bbox.xmax - px)), int(min(h, bbox.ymax - py))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = np.zeros_like(depth, bool)
    crop[EIGEN_CROP] = True
    g = depth[y1:y2, x1:x2][(crop[y1:y2, x1:x2]) & (depth[y1:y2, x1:x2] > MIN_D) & (depth[y1:y2, x1:x2] < MAX_D)]
    return float(np.percentile(g, 20)) if g.size >= 15 else None


def align_disparity_to_metric(pred_disp, gt, mask):
    x = pred_disp[mask].astype(np.float64)
    y = 1.0 / gt[mask].astype(np.float64)
    s, t = np.linalg.lstsq(np.stack([x, np.ones_like(x)], 1), y, rcond=None)[0]
    return (1.0 / np.clip(s * pred_disp + t, 1.0 / MAX_D, 1.0 / MIN_D)).astype(np.float32)


def abs_rel(pred, gt, mask):
    p = np.clip(pred[mask], MIN_D, MAX_D)
    g = gt[mask]
    return float(np.mean(np.abs(g - p) / g))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mat", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--variants", default="all", help="'all' hoặc danh sách tên cách nhau bằng dấu ;")
    ap.add_argument("--min-pixels", type=int, default=400)
    ap.add_argument("--match-frac", type=float, default=0.3)
    ap.add_argument("--near-m", type=float, default=1.5)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--half", choices=("all", "even", "odd"), default="all",
                    help="Chỉ chạy ảnh test ở vị trí chẵn/lẻ: fit hệ số trên nửa chẵn, đánh giá trên nửa lẻ")
    ap.add_argument("--extra-variant", action="append", default=[],
                    help="Thêm biến thể 'tên:yolov8s:metric:364:0.75' (detector:kiểu độ sâu:cỡ:hệ số)")
    ap.add_argument("--out", default="warning_nyu_labeled.json")
    args = ap.parse_args()

    from src.contracts.depth_map import DepthRepresentation
    from src.contracts.risk import DataQuality, RiskLevel
    from src.fusion.synchronizer import SynchronizedPair

    all_variants = dict(VARIANTS)
    for spec in args.extra_variant:
        vname, wname, kind, size, scale = spec.rsplit(":", 4)
        all_variants[vname] = (wname, kind, int(size), None if scale in ("", "none") else float(scale))
    if args.variants == "all":
        names_sel = list(all_variants)
    elif args.variants == "extra":
        names_sel = [spec.rsplit(":", 4)[0] for spec in args.extra_variant]
    else:
        names_sel = [v.strip() for v in args.variants.split(";")]
    variants = {k: all_variants[k] for k in names_sel}

    cfg = load_configs()
    alert_classes = set(cfg["model"]["detection"]["alert_classes"])
    erosion = float(cfg["model"]["depth"].get("roi_erosion_ratio", 0.15))

    # Model dùng chung giữa các biến thể (mỗi ảnh chỉ suy luận một lần cho mỗi model).
    detectors = {}
    for wname in {v[0] for v in variants.values()}:
        cfg_d = json.loads(json.dumps(cfg))
        cfg_d["model"]["detection"]["weights_path"] = f"models/weights/{wname}.pt"
        detectors[wname] = build_detector(cfg_d, device=args.device)
    depth_models = {}
    for _, kind, size, _ in variants.values():
        is_rel = kind.startswith("relative")
        key = ("relative" if is_rel else "metric", size)
        if key in depth_models:
            continue
        cfg_m = json.loads(json.dumps(cfg))
        cfg_m["model"]["depth"]["input_height"] = cfg_m["model"]["depth"]["input_width"] = size
        est = build_depth(cfg_m, device=args.device,
                          model_name="depth-anything/Depth-Anything-V2-Small-hf" if is_rel else None,
                          representation="relative_depth" if is_rel else "metric_depth",
                          metric_scale=None if is_rel else 1.0)
        if est.load_error:
            raise SystemExit(f"Không nạp được depth model {key}: {est.load_error}")
        depth_models[key] = est

    gt_rows = {v: [] for v in variants}       # mỗi vật thật gần/xa trong hành lang
    alert_rows = {v: [] for v in variants}    # mỗi đánh giá HIGH (precision)
    cond_rows = {v: [] for v in variants}     # recall có điều kiện kiểu cũ
    depth_err = {v: [] for v in variants}
    oracle_scales = defaultdict(list)   # theo tên biến thể: [(ảnh, s*)]
    images, gt_class_counts = [], Counter()
    t_start = time.monotonic()

    for k, mat_idx, bgr, depth, labels, inst, names in iter_labeled(args.mat, args.splits, args.limit):
        if (args.half == "even" and k % 2) or (args.half == "odd" and not k % 2):
            continue
        h, w = depth.shape
        name = f"test{k:03d}_mat{mat_idx}"
        images.append(name)
        packet = make_packet(np.ascontiguousarray(bgr), k)
        crop = np.zeros((h, w), bool)
        crop[EIGEN_CROP] = True
        valid = crop & (depth > MIN_D) & (depth < MAX_D)

        _, _, corridor = build_risk_stack(cfg)
        objs = gt_objects(depth, labels, inst, names, corridor, alert_classes, args.min_pixels)
        gt_class_counts.update(o["nyu_class"] for o in objs if o["gt_dist_m"] <= args.near_m)

        dets_by_w = {wn: d.detect(packet) for wn, d in detectors.items()}
        raw = {key: est.estimate(packet) for key, est in depth_models.items()}

        for vname, (wname, kind, size, scale) in variants.items():
            if kind.startswith("relative"):
                dm = raw[("relative", size)]
                if kind == "relative_aligned":
                    meters = align_disparity_to_metric(dm.values, depth, valid)
                    dm = dataclasses.replace(dm, representation=DepthRepresentation.METRIC_DEPTH, unit="meter",
                                             near_is_larger=False, values=meters,
                                             valid_mask=np.isfinite(meters) & (meters > 0))
                    depth_err[vname].append(abs_rel(meters, depth, valid))
            else:
                dm = raw[("metric", size)]
                if kind == "metric_oracle":
                    s = float(np.median(depth[valid] / np.clip(dm.values[valid], 1e-3, None)))
                    oracle_scales[vname].append((name, s))
                else:
                    s = float(scale)
                meters = dm.values * s
                dm = dataclasses.replace(dm, values=meters, valid_mask=dm.valid_mask & (meters > 0))
                depth_err[vname].append(abs_rel(meters, depth, valid))
            dm = dataclasses.replace(dm, frame_id=k)

            cfg_v = json.loads(json.dumps(cfg))
            cfg_v["model"]["depth"]["representation"] = ("relative_depth" if kind == "relative_minmax"
                                                         else "metric_depth")
            fsm, _, corr = build_risk_stack(cfg_v)
            det = dets_by_w[wname]
            dets = [dataclasses.replace(d, track_id=i + 1) for i, d in enumerate(det.detections)]
            det = dataclasses.replace(det, detections=dets)
            pair = SynchronizedPair(detection_result=det, depth_map=dm, data_quality=DataQuality.VALID,
                                    pair_skew_ms=0.0, effective_timestamp=packet.timestamp_mono)
            assessments = fsm.update(pair, current_mono=packet.timestamp_mono)

            high_boxes, any_boxes = [], []
            for d, a in zip(dets, assessments):
                any_boxes.append(d.bbox)
                if a.risk_level == RiskLevel.HIGH and fsm.class_filter.is_alert_candidate(d.class_name):
                    high_boxes.append(("detection", d.bbox, d.class_name))
                # recall có điều kiện kiểu cũ
                if fsm.class_filter.is_alert_candidate(d.class_name):
                    ov = corr.overlap_ratio(d.bbox, w, h)
                    if ov is not None and ov >= corr.min_overlap_ratio:
                        gd = eroded_gt_dist(d.bbox, depth, erosion)
                        if gd is not None:
                            cond_rows[vname].append({"image": name, "gt_dist_m": gd,
                                                     "system_high": a.risk_level == RiskLevel.HIGH})
            for a in assessments[len(dets):]:  # vật cản chung (không gắn detection)
                if a.risk_level == RiskLevel.HIGH and fsm.generic_obstacle_detector is not None:
                    found = fsm.generic_obstacle_detector.find(dm, [d.bbox for d in dets])
                    if found is not None and found.bbox is not None:
                        high_boxes.append(("generic", found.bbox, "vật cản"))

            for src, b, cname in high_boxes:
                alert_rows[vname].append({"image": name, "source": src, "class": cname,
                                          "gt_dist_m": eroded_gt_dist(b, depth, erosion)})
            for o in objs:
                warned_by = [src for src, b, _ in high_boxes if matches(b, o, args.match_frac)]
                detected = any(matches(b, o, args.match_frac) for b in any_boxes)
                gt_rows[vname].append({
                    "image": name, "nyu_class": o["nyu_class"], "alert_class": o["alert_class"],
                    "group": o["group"], "gt_dist_m": o["gt_dist_m"], "pixels": o["pixels"],
                    "warned": bool(warned_by), "warned_by": sorted(set(warned_by)), "detected": detected,
                })
        if k % 50 == 0:
            print(f"[{k}] {time.monotonic() - t_start:.0f}s  gt_in_corridor={len(objs)}", flush=True)

    def e2e(rows, group_filter, limit):
        sel = [r for r in rows if group_filter(r)]
        near = [r for r in sel if r["gt_dist_m"] <= limit]
        n = len(near)
        warned = sum(r["warned"] for r in near)
        det_miss = sum(1 for r in near if not r["detected"])
        risk_miss = sum(1 for r in near if r["detected"] and not r["warned"])
        by_generic = sum(1 for r in near if r["warned_by"] == ["generic"])
        ci = cluster_bootstrap_pr(sel, lambda r: r["image"], lambda r: r["warned"],
                                  lambda r: r["gt_dist_m"] <= limit, n_boot=args.n_boot, clusters=images)
        per_class = {}
        for c in sorted({r["nyu_class"] for r in near}):
            rc = [r for r in near if r["nyu_class"] == c]
            per_class[c] = {"n": len(rc), "recall": sum(r["warned"] for r in rc) / len(rc),
                            "detected": sum(r["detected"] for r in rc) / len(rc)}
        return {"n_near_objects": n, "warned": warned, "recall_end_to_end": ci["recall"],
                "miss_not_detected_by_yolo": det_miss, "miss_detected_but_not_high": risk_miss,
                "warned_only_by_generic_obstacle": by_generic,
                "share_detected": (n - det_miss) / n if n else None,
                "recall_given_detected": warned / (n - det_miss) if n - det_miss else None,
                "per_class": per_class}

    report = {
        "dataset": "NYU Depth V2 labeled, 654 ảnh test chuẩn (splits.mat), GT Kinect + nhãn vật",
        "num_images": len(images),
        "definitions": {
            "near_m": args.near_m, "min_pixels": args.min_pixels, "match_frac": args.match_frac,
            "gt_distance": "phân vị 20 độ sâu thật trên mask vật (Eigen crop)",
            "in_corridor": "bbox của mask giao hành lang >= min_overlap_ratio (luật của app)",
            "groups": {"alert": "lớp NYU ứng với alert_classes", "obstacle": "alert + vật cản không có lớp COCO"},
            "oracle": "biến thể có '(oracle)' dùng GT để căn tỉ lệ: cận trên tham khảo, không phải hệ thống thật",
        },
        "near_gt_objects_by_nyu_class": dict(gt_class_counts.most_common()),
        "variants": {},
    }
    for vname, (wname, kind, size, scale) in variants.items():
        rows = gt_rows[vname]
        prec = cluster_bootstrap_pr([r for r in alert_rows[vname] if r["gt_dist_m"] is not None],
                                    lambda r: r["image"], lambda r: True,
                                    lambda r: r["gt_dist_m"] <= args.near_m, n_boot=args.n_boot, clusters=images)
        cond = cluster_bootstrap_pr(cond_rows[vname], lambda r: r["image"], lambda r: r["system_high"],
                                    lambda r: r["gt_dist_m"] <= args.near_m, n_boot=args.n_boot, clusters=images)
        report["variants"][vname] = {
            "detector": wname, "depth": kind, "depth_input": size, "metric_scale": scale,
            "depth_abs_rel": float(np.mean(depth_err[vname])) if depth_err[vname] else None,
            "end_to_end_alert_classes": e2e(rows, lambda r: r["group"] == "alert", args.near_m),
            "end_to_end_all_obstacles": e2e(rows, lambda r: True, args.near_m),
            "high_alert_precision": prec["precision"] | {"n_alerts": prec["counts"]["tp"] + prec["counts"]["fp"]},
            "high_alerts_by_source": dict(Counter(r["source"] for r in alert_rows[vname])),
            "conditional_on_yolo (định nghĩa cũ)": {"precision": cond["precision"], "recall": cond["recall"],
                                                     "counts": cond["counts"]},
        }
        if kind == "metric_oracle":
            report["variants"][vname]["oracle_scale_per_image"] = summarize([x for _, x in oracle_scales[vname]])
            report["variants"][vname]["oracle_scale_values"] = oracle_scales[vname]
    report["half"] = args.half
    report["objects"] = {v: rows for v, rows in gt_rows.items()}
    report["alerts"] = {v: rows for v, rows in alert_rows.items()}
    out = args.out if os.path.isabs(args.out) else None
    path = save_json(os.path.basename(args.out), report) if out is None else None
    if out is not None:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1, default=float)
        path = out
    summary = {v: {"e2e_recall_alert": r["end_to_end_alert_classes"]["recall_end_to_end"],
                   "e2e_recall_all": r["end_to_end_all_obstacles"]["recall_end_to_end"],
                   "precision": r["high_alert_precision"],
                   "abs_rel": r["depth_abs_rel"]} for v, r in report["variants"].items()}
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=float))
    print("saved", path)


if __name__ == "__main__":
    main()
