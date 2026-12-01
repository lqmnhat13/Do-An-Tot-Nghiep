"""Tính điểm thử nghiệm người dùng (scripts/tinh_sus_nasa.py)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from tinh_sus_nasa import analyse, rank_biserial, sus_score  # noqa: E402


def row(nguoi, dk, sus=None, tlx=50, va=0, t=60.0):
    r = {"nguoi": nguoi, "dieu_kien": dk, "so_va_cham": str(va), "thoi_gian_s": str(t),
         "so_suyt_va": "0", "canh_bao_kip": "", "so_vat_can": "", "canh_bao_thua": ""}
    for i in range(1, 11):
        r[f"sus{i}"] = "" if sus is None else str(sus[i - 1])
    for k in ("tlx_tinh_than", "tlx_the_chat", "tlx_thoi_gian", "tlx_hieu_qua", "tlx_no_luc", "tlx_that_vong"):
        r[k] = str(tlx)
    return r


class TestSUS(unittest.TestCase):
    def test_best_and_worst(self):
        self.assertEqual(sus_score(row("a", "G+H", [5, 1] * 5)), 100.0)
        self.assertEqual(sus_score(row("a", "G+H", [1, 5] * 5)), 0.0)
        self.assertEqual(sus_score(row("a", "G+H", [3] * 10)), 50.0)

    def test_blank_sus_allowed_for_cane_only(self):
        self.assertIsNone(sus_score(row("a", "G")))


class TestPaired(unittest.TestCase):
    def test_rank_biserial_direction(self):
        self.assertEqual(rank_biserial([1, 2, 3], [2, 3, 4]), 1.0)
        self.assertEqual(rank_biserial([2, 3, 4], [1, 2, 3]), -1.0)
        self.assertEqual(rank_biserial([1, 1], [1, 1]), 0.0)

    def test_analyse_pairs_and_skips_example_rows(self):
        rows = [row("P01_VI_DU", "G"), row("P01_VI_DU", "G+H")]
        for i in range(6):
            rows.append(row(f"P{i:02d}", "G", va=2 + i % 2, t=90 + i))
            rows.append(row(f"P{i:02d}", "G+H", sus=[4, 2] * 5, va=i % 2, t=80 + i))
        rep = analyse(rows)
        self.assertEqual(rep["dieu_kien"]["G"]["so_va_cham"]["n"], 6)
        cmp_va = rep["so_sanh_cap"]["G -> G+H / so_va_cham"]
        self.assertEqual(cmp_va["n_cap"], 6)
        self.assertLess(cmp_va["r_rb"], 0)          # ít va chạm hơn khi có hệ thống
        self.assertEqual(rep["dieu_kien"]["G+H"]["sus"]["trung_vi"], 75.0)
        self.assertNotIn("G -> G+H / sus", rep["so_sanh_cap"])  # lượt G không có SUS


if __name__ == "__main__":
    unittest.main()
