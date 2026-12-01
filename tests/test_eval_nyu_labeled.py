"""Các hàm thuần của evaluation/benchmarks/eval_warning_nyu_labeled.py (dữ liệu tổng hợp, không cần NYU)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "evaluation", "benchmarks"))
_cwd = os.getcwd()
from eval_warning_nyu_labeled import box_mask_stats, eroded_gt_dist, gt_objects, matches  # noqa: E402
os.chdir(_cwd)  # common.py đổi thư mục làm việc khi import

from src.contracts.detection import BoundingBox  # noqa: E402
from src.fusion.walking_corridor import WalkingCorridor  # noqa: E402

H, W = 480, 640
NAMES = ["chair", "wall", "cabinet", "pillow"]  # nhãn 1..4


def scene():
    depth = np.full((H, W), 4.0, np.float32)
    labels = np.zeros((H, W), np.uint16)
    inst = np.zeros((H, W), np.uint8)
    # ghế giữa ảnh, gần (1,2 m)
    labels[250:400, 270:370], inst[250:400, 270:370] = 1, 1
    depth[250:400, 270:370] = 1.2
    # tủ ở rìa trái, ngoài hành lang
    labels[100:300, 0:60], inst[100:300, 0:60] = 3, 1
    # tường giữa (không phải vật cản)
    labels[50:150, 250:400], inst[50:150, 250:400] = 2, 1
    # gối giữa (đồ mềm, không tính)
    labels[200:240, 300:340], inst[200:240, 300:340] = 4, 1
    return depth, labels, inst


class TestGtObjects(unittest.TestCase):
    def test_only_obstacle_classes_in_corridor(self):
        depth, labels, inst = scene()
        objs = gt_objects(depth, labels, inst, NAMES, WalkingCorridor(), {"chair"}, min_pixels=400)
        self.assertEqual([o["nyu_class"] for o in objs], ["chair"])
        self.assertEqual(objs[0]["group"], "alert")
        self.assertAlmostEqual(objs[0]["gt_dist_m"], 1.2, places=3)

    def test_non_alert_class_is_obstacle_only(self):
        depth, labels, inst = scene()
        labels[labels == 1] = 3  # ghế đổi thành tủ
        objs = gt_objects(depth, labels, inst, NAMES, WalkingCorridor(), {"chair"}, min_pixels=400)
        self.assertEqual(objs[0]["group"], "obstacle_only")


class TestMatching(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((H, W), bool)
        self.mask[250:400, 270:370] = True
        self.obj = {"mask": self.mask}

    def test_box_covering_object_matches(self):
        cover, purity = box_mask_stats(BoundingBox(260, 240, 380, 410), self.mask)
        self.assertGreater(cover, 0.99)
        self.assertGreater(purity, 0.7)
        self.assertTrue(matches(BoundingBox(260, 240, 380, 410), self.obj, 0.3))

    def test_far_box_does_not_match(self):
        self.assertFalse(matches(BoundingBox(0, 0, 100, 100), self.obj, 0.3))

    def test_eroded_gt_distance_uses_near_part(self):
        depth = np.full((H, W), 3.0, np.float32)
        depth[250:400, 270:370] = 1.0
        self.assertAlmostEqual(eroded_gt_dist(BoundingBox(270, 250, 370, 400), depth, 0.15), 1.0)


if __name__ == "__main__":
    unittest.main()
