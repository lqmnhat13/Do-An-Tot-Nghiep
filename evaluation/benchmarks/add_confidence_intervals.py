#!/usr/bin/env python3
"""Tính khoảng tin cậy 95% cho các tỉ lệ chính từ file kết quả có sẵn (không chạy lại model).

- depth_warning_nyu.json: precision/recall cảnh báo HIGH, bootstrap theo ẢNH (cần khoá "objects").
- warning_nyu_labeled.json: recall đầu-cuối, bootstrap theo ảnh (cần khoá "objects").
- warning_tum_*.json: bootstrap theo KHỐI thời gian nếu file có khoá "objects" (bản mới của
  eval_warning_tum.py); file cũ chỉ có số đếm thì dùng Wilson, ghi rõ là lạc quan (frame không độc lập).
- detection_coco*.json: recall theo lớp tại ngưỡng của app (Wilson trên số vật).
- guardrail*.json: tỉ lệ chặn đúng (Wilson trên số câu).

Chạy: python add_confidence_intervals.py DIR [--out DIR/confidence_intervals.json] [--md bang.md]
"""

import argparse
import glob
import json
import os

from stats import block_bootstrap_pr, cluster_bootstrap_pr, fmt_ci, wilson_ci


def nyu(path, n_boot):
    d = json.load(open(path, encoding="utf-8"))
    rows = d.get("objects") or []
    if not rows:
        return None
    imgs = sorted({r["image"] for r in rows})
    heldout = set(imgs[1::2])  # cùng quy ước với eval_depth_warning_nyu.py
    out = {"_note": ("Bootstrap theo ảnh trên các ảnh có ít nhất một vật alert_classes trong hành lang "
                     f"({len(imgs)} ảnh); ảnh không có vật không góp số đếm nào nên không đổi kết quả.")}
    for limit in (1.0, 1.5, 2.0):
        for subset, sub in (("all", rows), ("heldout", [r for r in rows if r["image"] in heldout])):
            out[f"gt<= {limit}m/{subset}"] = cluster_bootstrap_pr(
                sub, lambda r: r["image"], lambda r: r["system_high"],
                lambda r, L=limit: r["gt_dist_m"] <= L, n_boot=n_boot)
    return out


def nyu_labeled(path, n_boot):
    d = json.load(open(path, encoding="utf-8"))
    return d.get("confidence_intervals")


def tum(path, n_boot):
    d = json.load(open(path, encoding="utf-8"))
    if d.get("objects"):
        rows = [r for r in d["objects"] if r["risk"] != "UNDETERMINED"]
        return {f"object <= {L}m": block_bootstrap_pr(
            rows, lambda r: r["t"], 1.0, lambda r: r["risk"] == "HIGH",
            lambda r, L=L: r["gt_dist_m"] <= L, n_boot=n_boot) for L in (1.0, 1.5)}
    out = {"_note": ("File cũ không lưu từng frame: khoảng Wilson coi mỗi lượt vật-frame là độc lập nên "
                     "HẸP HƠN thực tế. Chạy lại eval_warning_tum.py (bản mới) để có bootstrap theo khối 1 s.")}
    for key, c in d.get("object_level", {}).items():
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        out[f"object {key}"] = {"precision": wilson_ci(tp, tp + fp), "recall": wilson_ci(tp, tp + fn)}
    return out


def coco(path):
    d = json.load(open(path, encoding="utf-8"))
    op = d.get("operating_point_app_conf") or {}
    out = {"weights": d.get("weights"), "confidence": op.get("confidence")}
    for cls, c in (op.get("per_class") or {}).items():
        gt = int(c["gt"])
        out[cls] = {"recall": wilson_ci(int(round(c["recall"] * gt)), gt)}
    if op:
        out["_all"] = {"recall": wilson_ci(int(op["tp"]), int(op["gt"])),
                       "precision": wilson_ci(int(op["tp"]), int(op["tp"] + op["fp"]))}
    return out


def guardrail(path):
    d = json.load(open(path, encoding="utf-8"))
    out = {}
    for key in ("refuse", "allow"):
        q = (d.get("questions") or {}).get(key)
        if q:
            out[f"questions/{key}"] = wilson_ci(q["correct"], q["n"])
    if d.get("answers"):
        out["answers"] = wilson_ci(d["answers"]["correct"], d["answers"]["n"])
    for name, sec in (d.get("sets") or {}).items():
        for key in ("refuse", "allow"):
            if key in sec:
                out[f"{name}/{key}"] = wilson_ci(sec[key]["correct"], sec[key]["n"])
    return out


def to_markdown(report):
    lines = ["| Chỉ số | Tập | Ước lượng [KTC 95%] | Phương pháp |", "|---|---|---|---|"]
    for fname, sec in report.items():
        if not isinstance(sec, dict):
            continue
        for key, val in sec.items():
            if key.startswith("_") and key != "_all" or not isinstance(val, dict):
                continue
            for metric in ("precision", "recall"):
                if metric in val:
                    lines.append(f"| {metric} {key} | {fname} | {fmt_ci(val[metric])} | "
                                 f"{val.get('method', val[metric].get('method', ''))} |")
            if "estimate" in val:
                lines.append(f"| {key} | {fname} | {fmt_ci(val)} | {val.get('method', '')} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    report = {}
    for path in sorted(glob.glob(os.path.join(args.result_dir, "*.json"))):
        name = os.path.basename(path)
        if name.startswith("depth_warning_nyu"):
            sec = nyu(path, args.n_boot)
        elif name.startswith("warning_nyu_labeled"):
            sec = nyu_labeled(path, args.n_boot)
        elif name.startswith("warning_tum_"):
            sec = tum(path, args.n_boot)
        elif name.startswith("detection_coco"):
            sec = coco(path)
        elif name.startswith("guardrail"):
            sec = guardrail(path)
        else:
            continue
        if sec:
            report[name] = sec
    out = args.out or os.path.join(args.result_dir, "confidence_intervals.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    md = to_markdown(report)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as f:
            f.write(md)
    print(md)
    print("saved", out)


if __name__ == "__main__":
    main()
