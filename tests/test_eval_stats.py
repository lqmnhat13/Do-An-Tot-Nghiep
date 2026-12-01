"""Khoảng tin cậy trong evaluation/benchmarks/stats.py (chỉ numpy, chạy được trên CI)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "evaluation", "benchmarks"))

from stats import block_bootstrap_pr, cluster_bootstrap_pr, fmt_ci, wilson_ci  # noqa: E402


class TestWilson(unittest.TestCase):
    def test_known_value(self):
        ci = wilson_ci(22, 30)  # bộ guardrail gốc: chặn đúng 22/30
        self.assertAlmostEqual(ci["estimate"], 22 / 30)
        self.assertAlmostEqual(ci["lo"], 0.5555, places=3)
        self.assertAlmostEqual(ci["hi"], 0.8582, places=3)

    def test_edges(self):
        self.assertEqual(wilson_ci(0, 10)["lo"], 0.0)
        self.assertGreater(wilson_ci(0, 10)["hi"], 0.0)
        self.assertAlmostEqual(wilson_ci(10, 10)["hi"], 1.0)
        self.assertLess(wilson_ci(10, 10)["lo"], 1.0)
        self.assertIsNone(wilson_ci(0, 0)["estimate"])


def rows_for(images):
    """Mỗi ảnh: list (dự đoán HIGH, gần thật)."""
    out = []
    for img, objs in images.items():
        for pred, pos in objs:
            out.append({"image": img, "pred": pred, "pos": pos})
    return out


class TestClusterBootstrap(unittest.TestCase):
    def test_point_estimate_matches_counts_and_ci_contains_it(self):
        images = {f"i{k}": [(k % 3 != 0, k % 2 == 0), (True, True)] for k in range(60)}
        rows = rows_for(images)
        out = cluster_bootstrap_pr(rows, lambda r: r["image"], lambda r: r["pred"], lambda r: r["pos"],
                                   n_boot=500)
        c = out["counts"]
        self.assertAlmostEqual(out["recall"]["estimate"], c["tp"] / (c["tp"] + c["fn"]))
        self.assertAlmostEqual(out["precision"]["estimate"], c["tp"] / (c["tp"] + c["fp"]))
        for m in ("precision", "recall"):
            self.assertLessEqual(out[m]["lo"], out[m]["estimate"])
            self.assertGreaterEqual(out[m]["hi"], out[m]["estimate"])
        self.assertEqual(out["n_clusters"], 60)

    def test_deterministic_with_seed(self):
        rows = rows_for({f"i{k}": [(k % 2 == 0, k % 3 == 0)] for k in range(40)})
        a = cluster_bootstrap_pr(rows, lambda r: r["image"], lambda r: r["pred"], lambda r: r["pos"], n_boot=300)
        b = cluster_bootstrap_pr(rows, lambda r: r["image"], lambda r: r["pred"], lambda r: r["pos"], n_boot=300)
        self.assertEqual(a["recall"], b["recall"])

    def test_correlated_clusters_give_wider_interval_than_independent(self):
        # Cùng tỉ lệ 50% recall, nhưng một bên mỗi ảnh "tất cả đúng hoặc tất cả sai" (10 vật/ảnh).
        corr = rows_for({f"i{k}": [(k % 2 == 0, True)] * 10 for k in range(40)})
        indep = rows_for({f"i{k}": [(j % 2 == 0, True) for j in range(10)] for k in range(40)})
        f = (lambda r: r["image"], lambda r: r["pred"], lambda r: r["pos"])
        w_corr = cluster_bootstrap_pr(corr, *f, n_boot=800)["recall"]
        w_ind = cluster_bootstrap_pr(indep, *f, n_boot=800)["recall"]
        self.assertGreater(w_corr["hi"] - w_corr["lo"], 3 * (w_ind["hi"] - w_ind["lo"]))

    def test_empty(self):
        out = cluster_bootstrap_pr([], lambda r: 0, lambda r: True, lambda r: True)
        self.assertIsNone(out["recall"]["estimate"])


class TestBlockBootstrap(unittest.TestCase):
    def test_blocks_by_time(self):
        rows = [{"t": i / 30.0, "pred": (i // 30) % 2 == 0, "pos": True} for i in range(300)]
        out = block_bootstrap_pr(rows, lambda r: r["t"], 1.0, lambda r: r["pred"], lambda r: r["pos"], n_boot=400)
        self.assertEqual(out["n_clusters"], 10)
        self.assertAlmostEqual(out["recall"]["estimate"], 0.5)
        self.assertLess(out["recall"]["lo"], 0.4)


class TestFormat(unittest.TestCase):
    def test_vietnamese_decimal_comma(self):
        self.assertEqual(fmt_ci({"estimate": 0.72, "lo": 0.66, "hi": 0.78}), "0,72 [0,66; 0,78]")
        self.assertEqual(fmt_ci(None), "–")


if __name__ == "__main__":
    unittest.main()
