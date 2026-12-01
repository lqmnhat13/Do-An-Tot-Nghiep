#!/usr/bin/env python3
"""Tính SUS, NASA-TLX (raw) và số liệu khách quan của thử nghiệm người dùng sơ bộ.

Đầu vào: CSV theo mẫu docs/thu_nghiem_nguoi_dung/bang_ket_qua_mau.csv, mỗi dòng = 1 người x 1 điều kiện.
  SUS = 2,5 x [(tổng câu lẻ - 5) + (25 - tổng câu chẵn)]  (0-100, cao = dễ dùng; để trống ở lượt G).
  Raw TLX = trung bình 6 thang (0-100, thấp = ít tải; thang "hiệu quả" dùng 0 = rất tốt).
So sánh cặp (cùng người, hai điều kiện): Wilcoxon dấu-hạng + cỡ hiệu ứng r_rb (tương quan
hạng-hai-dãy ghép cặp, -1..1; dương = điều kiện thứ hai lớn hơn). Với n nhỏ, p-value chỉ để tham khảo.

    python scripts/tinh_sus_nasa.py docs/thu_nghiem_nguoi_dung/bang_ket_qua.csv --out ket_qua.json
"""
import argparse
import csv
import json
from collections import defaultdict
from statistics import median

TLX = ["tlx_tinh_than", "tlx_the_chat", "tlx_thoi_gian", "tlx_hieu_qua", "tlx_no_luc", "tlx_that_vong"]
METRICS = ("sus", "tlx", "so_va_cham", "so_suyt_va", "thoi_gian_s", "ti_le_canh_bao_kip", "canh_bao_thua")


def _num(row, key):
    value = (row.get(key) or "").strip().replace(",", ".")
    return float(value) if value else None


def sus_score(row):
    items = [_num(row, f"sus{i}") for i in range(1, 11)]
    if any(v is None for v in items):
        return None
    if any(not 1 <= v <= 5 for v in items):
        raise ValueError(f"{row.get('nguoi')}: điểm SUS phải trong 1..5")
    return 2.5 * ((sum(items[0::2]) - 5) + (25 - sum(items[1::2])))


def tlx_score(row):
    items = [_num(row, k) for k in TLX]
    if any(v is None for v in items):
        return None
    return sum(items) / len(items)


def row_metrics(row):
    kip, tong = _num(row, "canh_bao_kip"), _num(row, "so_vat_can")
    return {"sus": sus_score(row), "tlx": tlx_score(row), "so_va_cham": _num(row, "so_va_cham"),
            "so_suyt_va": _num(row, "so_suyt_va"), "thoi_gian_s": _num(row, "thoi_gian_s"),
            "ti_le_canh_bao_kip": (kip / tong) if kip is not None and tong else None,
            "canh_bao_thua": _num(row, "canh_bao_thua")}


def describe(values):
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return {"n": 0}

    def q(p):
        k = (len(vals) - 1) * p
        lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
        return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)
    return {"n": len(vals), "trung_vi": median(vals), "q1": q(0.25), "q3": q(0.75),
            "trung_binh": sum(vals) / len(vals), "nho_nhat": vals[0], "lon_nhat": vals[-1]}


def rank_biserial(x, y):
    """Cỡ hiệu ứng ghép cặp: (tổng hạng dương - tổng hạng âm) / tổng hạng, bỏ cặp bằng nhau."""
    diffs = [b - a for a, b in zip(x, y) if b != a]
    if not diffs:
        return 0.0
    order = sorted(range(len(diffs)), key=lambda i: abs(diffs[i]))
    ranks = [0.0] * len(diffs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and abs(diffs[order[j + 1]]) == abs(diffs[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    pos = sum(r for r, d in zip(ranks, diffs) if d > 0)
    neg = sum(r for r, d in zip(ranks, diffs) if d < 0)
    return (pos - neg) / (pos + neg)


def analyse(rows):
    per = defaultdict(dict)
    for r in rows:
        if r["nguoi"].endswith("_VI_DU"):
            continue
        per[r["dieu_kien"]][r["nguoi"]] = row_metrics(r)
    report = {"dieu_kien": {c: {m: describe([p[m] for p in people.values()]) for m in METRICS}
                            for c, people in per.items()}}
    conds = sorted(per)
    tests = {}
    for i, a in enumerate(conds):
        for b in conds[i + 1:]:
            for m in METRICS:
                pairs = [(per[a][p][m], per[b][p][m]) for p in sorted(set(per[a]) & set(per[b]))
                         if per[a][p][m] is not None and per[b][p][m] is not None]
                if len(pairs) < 2:
                    continue
                x, y = [p[0] for p in pairs], [p[1] for p in pairs]
                entry = {"n_cap": len(pairs), "r_rb": rank_biserial(x, y),
                         "trung_vi_chenh_lech": median(b_ - a_ for a_, b_ in pairs)}
                if any(u != v for u, v in pairs) and len(pairs) >= 5:
                    try:
                        from scipy.stats import wilcoxon
                        stat = wilcoxon(x, y)
                        entry.update({"W": float(stat.statistic), "p": float(stat.pvalue)})
                    except Exception as exc:  # scipy thiếu hoặc lỗi
                        entry["p"] = f"không tính được: {exc}"
                tests[f"{a} -> {b} / {m}"] = entry
    report["so_sanh_cap"] = tests
    report["ghi_chu"] = ("Thử nghiệm sơ bộ, mẫu nhỏ: nhấn vào cỡ hiệu ứng và số liệu từng người; "
                         "không dùng để khẳng định an toàn.")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    with open(args.csv, encoding="utf-8-sig") as f:
        report = analyse(list(csv.DictReader(f)))
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
