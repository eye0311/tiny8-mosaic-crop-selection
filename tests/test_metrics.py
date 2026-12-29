from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from evaluation import analyze_blind as blind
from evaluation.bootstrap import draws
from evaluation.fixed_fp import precompute_eqfp_cache
from evaluation.calibration import reliability
from evaluation.official_igr import outside, region_tiles


class TestMetrics(unittest.TestCase):
    def test_preflight_requires_matching_digest(self):
        plan = blind.read(blind.PLAN)
        with patch.object(blind, "sha", return_value="bad"):
            with self.assertRaisesRegex(ValueError, "Weight mismatch"):
                blind.preflight(plan, Path(), False)

    def test_projection_checks_only(self):
        rec = dict(ori_width=640, ori_height=640, ratio_pad=[[1, 1.005], [0, 0]],
                   gt=[dict(cls=0, xyxy=[100, 12, 104, 20])])
        records = {"i": rec}
        with TemporaryDirectory() as tmp:
            g, _, _ = blind.ground_truth(records, Path(tmp)/"missing")
        rec["gt"][0]["xyxy"] = [100.5, 12, 104.52, 20]
        self.assertLess(blind.check_gt(records, g)[1], 1e-10)
        np.testing.assert_array_equal(g.gt["i"]["boxes"], [[100, 12, 104, 20]])
        rec["gt"][0]["xyxy"][0] += .021
        with self.assertRaisesRegex(ValueError, "residual"):
            blind.check_gt(records, g)

    def test_ties_and_reweighting(self):
        o = dict(score=np.array([.8, .8, .8, .1, .09]), match=np.array([0, -1, -1, 1, -1]),
                 img=np.array([0, 0, 1, 1, 1]))
        result = draws(precompute_eqfp_cache(o), np.array([[1, 1], [2, 0]]),
                       np.array([[1, 2], [1, 2]]), np.array([[2], [2]]), [np.ones(2, bool)])
        np.testing.assert_equal(result[:, :, 0], [[0, 100], [0, 100]])
        cal = reliability(o, True)
        self.assertEqual(cal["n"], 4)
        self.assertAlmostEqual(cal["ece"], (.9 + 3*.8 - 1) / 4)

    def test_ignored_regions(self):
        tiles = region_tiles(np.array([[2, 2, 12, 12], [6, 6, 10, 10]]), 64, 64)
        boxes = np.array([[4, 4, 4, 4], [48, 48, 4, 4]])
        np.testing.assert_array_equal(outside(boxes, tiles), [False, True])

    def test_complete_synthetic_report(self):
        plan = blind.read(blind.PLAN)
        plan["bootstrap"]["draws"] = 2
        rows, boxes = [], []
        for i, size in enumerate([4, 8, 12, 25, 3, 6, 9, 40, 5, 32]):
            x = 50*i + 1
            rows.append(f"{x},1,{size},{size},1,{i+1},0,0,")
            boxes.append(dict(cls=i, xyxy=[x, 1, x+size, 1+size]))
        record = dict(ori_width=640, ori_height=640, ratio_pad=[[1, 1], [0, 0]], gt=boxes,
                      predictions=[dict(box, score=.95) for box in boxes])
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            (root/"i.txt").write_text("\n".join(rows), encoding="utf8")
            with patch.object(blind, "records", return_value={"i": record}):
                result = blind.analyze(plan, {"i": None}, root, root, root, None)
        result["weight_check"] = "synthetic"
        json.dumps(result, allow_nan=False)
        self.assertIn("Tiny8-C", blind.render(result))
        ci = [v for group in result["ci95"].values() for pair in group.values() for v in pair.values()]
        self.assertEqual(len(ci), 986)
        self.assertTrue(all(v == dict(delta_pp=0, low=0, high=0) for v in ci))
        a = result["models"]["P2_s0"]["A"]
        self.assertAlmostEqual(a["640"]["native"]["map5095"], 99.5)
        self.assertAlmostEqual(a["960"]["official"]["AP"], 100)
        self.assertAlmostEqual(a["960"]["coco"]["≤4"][1], 100)
        self.assertEqual(a["froc"]["1.0"]["recalls"]["≤4"], 100)
