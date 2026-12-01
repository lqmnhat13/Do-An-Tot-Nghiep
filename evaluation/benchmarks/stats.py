"""Khoảng tin cậy cho các tỉ lệ precision/recall trong bộ đánh giá.

Phản biện SSRC 444 (phiếu A, ý 5): "Bổ sung khoảng tin cậy (bootstrap theo ảnh/chuỗi) cho các tỉ lệ
precision/recall chính". Các mẫu trong cùng một ảnh (NYU) hay cùng một đoạn video (TUM) không độc
lập với nhau, nên:

- NYU: bootstrap theo CỤM = ảnh (lấy lại ảnh có hoàn lại, giữ nguyên mọi vật trong ảnh đó).
- TUM: bootstrap theo KHỐI thời gian liên tiếp (mặc định 1 s = 30 frame) vì khung hình kề nhau gần
  như giống hệt; lấy mẫu từng frame sẽ cho khoảng tin cậy hẹp giả tạo.
- Tỉ lệ đếm được từ các ca độc lập (câu hỏi guardrail, ảnh COCO theo lớp) thì dùng Wilson.

Chỉ dùng numpy, không cần model: chạy được trên CI và trên file kết quả cũ.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Hashable, List, Optional, Sequence

import numpy as np

DEFAULT_N_BOOT = 2000
DEFAULT_SEED = 0


def wilson_ci(k: int, n: int, z: float = 1.959964) -> Dict[str, Optional[float]]:
    """Khoảng Wilson 95% cho tỉ lệ k/n (đúng cả khi k = 0 hoặc k = n)."""
    if n <= 0:
        return {"estimate": None, "lo": None, "hi": None, "k": k, "n": n, "method": "wilson"}
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {"estimate": p, "lo": max(0.0, centre - half), "hi": min(1.0, centre + half),
            "k": int(k), "n": int(n), "method": "wilson"}


def pr_counts(rows: Sequence[dict], is_pred: Callable[[dict], bool],
              is_pos: Callable[[dict], bool]) -> Dict[str, int]:
    tp = sum(1 for r in rows if is_pred(r) and is_pos(r))
    fp = sum(1 for r in rows if is_pred(r) and not is_pos(r))
    fn = sum(1 for r in rows if not is_pred(r) and is_pos(r))
    return {"tp": tp, "fp": fp, "fn": fn}


def _ratio(a: float, b: float) -> Optional[float]:
    return a / b if b else None


def _percentile_ci(samples: List[float], alpha: float) -> Dict[str, Optional[float]]:
    vals = np.asarray([s for s in samples if s is not None and np.isfinite(s)], dtype=np.float64)
    if vals.size == 0:
        return {"lo": None, "hi": None, "valid_resamples": 0}
    return {"lo": float(np.percentile(vals, 100 * alpha / 2)),
            "hi": float(np.percentile(vals, 100 * (1 - alpha / 2))),
            "valid_resamples": int(vals.size)}


def _resampled_counts(groups: List[np.ndarray], n_boot: int, seed: int) -> np.ndarray:
    """groups[i] = (tp, fp, fn) của cụm/khối i. Trả mảng (n_boot, 3) tổng đếm của mỗi lần lấy lại."""
    counts = np.asarray(groups, dtype=np.int64).reshape(-1, 3)
    rng = np.random.default_rng(seed)
    n = counts.shape[0]
    idx = rng.integers(0, n, size=(n_boot, n))
    return counts[idx].sum(axis=1)


def _pr_from_counts(counts: np.ndarray, alpha: float, point: Dict[str, int]) -> Dict[str, dict]:
    prec = [_ratio(tp, tp + fp) for tp, fp, _ in counts]
    rec = [_ratio(tp, tp + fn) for tp, _, fn in counts]
    p_hat = _ratio(point["tp"], point["tp"] + point["fp"])
    r_hat = _ratio(point["tp"], point["tp"] + point["fn"])
    return {
        "precision": {"estimate": p_hat, **_percentile_ci(prec, alpha)},
        "recall": {"estimate": r_hat, **_percentile_ci(rec, alpha)},
    }


def cluster_bootstrap_pr(rows: Sequence[dict], cluster_key: Callable[[dict], Hashable],
                         is_pred: Callable[[dict], bool], is_pos: Callable[[dict], bool],
                         n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED,
                         alpha: float = 0.05,
                         clusters: Optional[Sequence[Hashable]] = None) -> Dict[str, object]:
    """Precision/recall kèm khoảng tin cậy percentile bootstrap theo cụm.

    ``clusters``: danh sách mọi cụm (kể cả cụm không có dòng nào, ví dụ ảnh không có vật nào trong
    hành lang); mặc định là các cụm xuất hiện trong ``rows``.
    """
    by_cluster: Dict[Hashable, List[dict]] = {}
    for r in rows:
        by_cluster.setdefault(cluster_key(r), []).append(r)
    keys = list(clusters) if clusters is not None else sorted(by_cluster, key=str)
    groups = []
    for k in keys:
        c = pr_counts(by_cluster.get(k, []), is_pred, is_pos)
        groups.append((c["tp"], c["fp"], c["fn"]))
    point = pr_counts(rows, is_pred, is_pos)
    out: Dict[str, object] = {"counts": point, "n_clusters": len(keys), "n_boot": n_boot,
                              "method": "cluster_bootstrap_percentile", "alpha": alpha, "seed": seed}
    if not keys:
        out.update({"precision": {"estimate": None}, "recall": {"estimate": None}})
        return out
    out.update(_pr_from_counts(_resampled_counts(groups, n_boot, seed), alpha, point))
    return out


def block_bootstrap_pr(rows: Sequence[dict], time_key: Callable[[dict], float], block_sec: float,
                       is_pred: Callable[[dict], bool], is_pos: Callable[[dict], bool],
                       n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED,
                       alpha: float = 0.05) -> Dict[str, object]:
    """Như cluster_bootstrap_pr nhưng cụm = khối thời gian liên tiếp dài ``block_sec`` giây."""
    if not rows:
        return cluster_bootstrap_pr([], lambda r: 0, is_pred, is_pos, n_boot, seed, alpha)
    t0 = min(time_key(r) for r in rows)
    t1 = max(time_key(r) for r in rows)
    n_blocks = int((t1 - t0) // block_sec) + 1
    out = cluster_bootstrap_pr(rows, lambda r: int((time_key(r) - t0) // block_sec), is_pred, is_pos,
                               n_boot, seed, alpha, clusters=list(range(n_blocks)))
    out["method"] = "block_bootstrap_percentile"
    out["block_sec"] = block_sec
    return out


def fmt_ci(entry: Optional[dict], digits: int = 2) -> str:
    """'0,72 [0,66; 0,78]' (dấu phẩy thập phân kiểu Việt) cho bảng trong báo cáo."""
    if not entry or entry.get("estimate") is None:
        return "–"

    def f(x):
        return f"{x:.{digits}f}".replace(".", ",")
    if entry.get("lo") is None:
        return f(entry["estimate"])
    return f"{f(entry['estimate'])} [{f(entry['lo'])}; {f(entry['hi'])}]"
