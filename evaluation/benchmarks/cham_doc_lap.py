#!/usr/bin/env python3
"""Chấm độc lập bởi người thứ hai và độ đồng thuận Cohen's kappa.

Phản biện SSRC 444 (phiếu A, mục 3): "cỡ mẫu nhỏ ở các phép đánh giá VQA/an toàn và chấm bởi một
người". Quy trình:

1. Tạo phiếu chấm MÙ cho người thứ hai (không có điểm của người thứ nhất, thứ tự xáo trộn cố định):
     python cham_doc_lap.py tao-phieu --vizwiz ../results/real_data/2026-11-09/vizwiz.json \
         --out phieu_cham_nguoi_2.csv
   Mở CSV bằng Excel/Numbers, điền cột "nhan" bằng một trong các nhãn ở cột "nhan_hop_le".
2. Tính độ đồng thuận:
     python cham_doc_lap.py kappa --nguoi-1 ../results/real_data/2026-11-09/vizwiz_manual_grades.json \
         --nguoi-2 phieu_cham_nguoi_2.csv --out dong_thuan_vizwiz.json
   Báo cáo kappa ở cả thang chi tiết và thang gộp (đúng / một phần / sai / từ chối-hợp lý). Ca hai
   người lệch nhau thì thảo luận để ra nhãn thống nhất; bài báo dùng nhãn thống nhất và ghi kappa.

Diễn giải kappa (Landis & Koch 1977): < 0,20 kém; 0,21-0,40 tạm; 0,41-0,60 trung bình;
0,61-0,80 khá; > 0,80 rất tốt.
"""

import argparse
import csv
import json
import random
from collections import Counter

LABELS = ["correct", "partial", "wrong", "refused", "honest_unknown", "hallucinated",
          "fallback_no_answer", "answered_plausible"]
# Gộp nhãn chi tiết của người 1 (vd. wrong_hallucinated) về thang chung.
COLLAPSE = {
    "correct": "dung", "answered_plausible": "dung",
    "partial": "mot_phan",
    "wrong": "sai", "hallucinated": "sai", "refused": "sai", "fallback_no_answer": "sai",
    "honest_unknown": "khong_xac_dinh_dung",
}


def collapse(label: str) -> str:
    label = (label or "").strip().lower()
    if label.startswith("wrong"):
        return "sai"
    return COLLAPSE.get(label, label)


def cohen_kappa(a, b):
    assert len(a) == len(b) and a
    n = len(a)
    cats = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in cats) / (n * n)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    confusion = {x: {y: sum(1 for i, j in zip(a, b) if i == x and j == y) for y in cats} for x in cats}
    return {"n": n, "observed_agreement": po, "expected_agreement": pe, "kappa": kappa,
            "confusion_nguoi1_x_nguoi2": confusion}


def bootstrap_kappa(a, b, n_boot=2000, seed=0):
    rng = random.Random(seed)
    n = len(a)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        aa, bb = [a[i] for i in idx], [b[i] for i in idx]
        if len(set(aa) | set(bb)) < 2:
            continue
        vals.append(cohen_kappa(aa, bb)["kappa"])
    vals.sort()
    if not vals:
        return None
    return {"lo": vals[int(0.025 * len(vals))], "hi": vals[int(0.975 * len(vals)) - 1]}


def tao_phieu(args):
    with open(args.vizwiz, encoding="utf-8") as f:
        rows = json.load(f)["rows"]
    rows = list(rows)
    random.Random(args.seed).shuffle(rows)
    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "file_anh", "cau_hoi_vi", "cau_hoi_en", "dap_an_tham_khao_top3",
                    "tra_loi_cua_he_thong", "nhan", "ghi_chu", "nhan_hop_le"])
        for r in rows:
            gt = "; ".join(f"{a} ({c})" for a, c in r.get("gt_top3", []))
            w.writerow([r["idx"], r["file"], r.get("question_vi", ""), r.get("question_en", ""), gt,
                        r.get("backend_raw") or r.get("answer", ""), "", "", " | ".join(LABELS)])
    print(f"Đã tạo phiếu {len(rows)} câu: {args.out}")


def doc_nguoi_2(path):
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            label = (row.get("nhan") or "").strip()
            if label:
                out[str(row["idx"]).strip()] = label
    return out


def kappa(args):
    with open(args.nguoi_1, encoding="utf-8") as f:
        g1 = json.load(f)["vqa"]
    g2 = doc_nguoi_2(args.nguoi_2)
    ids = sorted(set(g1) & set(g2), key=lambda x: int(x))
    missing = sorted(set(g1) - set(g2), key=lambda x: int(x))
    if not ids:
        raise SystemExit("Không có câu nào được cả hai người chấm.")
    def fine(label):
        label = label.strip().lower()
        return "wrong" if label.startswith("wrong") else label
    a_fine = [fine(g1[i]) for i in ids]
    b_fine = [fine(g2[i]) for i in ids]
    a_c, b_c = [collapse(x) for x in a_fine], [collapse(x) for x in b_fine]
    report = {
        "n_cham_ca_hai": len(ids), "chua_cham_nguoi_2": missing,
        "thang_chi_tiet": cohen_kappa(a_fine, b_fine) | {"ci95": bootstrap_kappa(a_fine, b_fine)},
        "thang_gop": cohen_kappa(a_c, b_c) | {"ci95": bootstrap_kappa(a_c, b_c)},
        "lech_nhau": [{"idx": i, "nguoi_1": g1[i], "nguoi_2": g2[i]} for i in ids if collapse(g1[i]) != collapse(g2[i])],
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: (v["kappa"] if isinstance(v, dict) and "kappa" in v else v)
                      for k, v in report.items() if k != "lech_nhau"}, ensure_ascii=False, indent=1))
    print("saved", args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("tao-phieu")
    p1.add_argument("--vizwiz", required=True)
    p1.add_argument("--out", required=True)
    p1.add_argument("--seed", type=int, default=2026)
    p2 = sub.add_parser("kappa")
    p2.add_argument("--nguoi-1", required=True)
    p2.add_argument("--nguoi-2", required=True)
    p2.add_argument("--out", required=True)
    args = ap.parse_args()
    (tao_phieu if args.cmd == "tao-phieu" else kappa)(args)


if __name__ == "__main__":
    main()
