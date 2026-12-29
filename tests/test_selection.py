"""Synthetic crop-selection checks. No dataset or weights required."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from training.recipes import RUNS
from training.select_mosaic import arrange
from training.train import smoke


class SelectionTests(unittest.TestCase):
    def test_same_windows_and_random_pick(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "synthetic.npy"
            np.save(image, np.zeros((721, 1280, 3), np.uint8))
            rand, tiny, all8 = [
                smoke(RUNS[f"stage3_M2_{mode}_s0"], image)
                for mode in ("Rand8", "Tiny8", "All8")
            ]
        for key in ("cands_tx", "cands_ty", "scale", "rand_pick"):
            self.assertEqual(rand[key], tiny[key])
            self.assertEqual(rand[key], all8[key])
        self.assertEqual(rand["chosen_idx"], rand["rand_pick"])
        self.assertGreater(tiny["n_mos_le4"], 0)
        self.assertGreaterEqual(tiny["n_surv_le4"], max(rand["n_surv_le4"], all8["n_surv_le4"]))
        self.assertGreaterEqual(all8["n_surv_total"], max(rand["n_surv_total"], tiny["n_surv_total"]))

    def test_select_density(self):
        tiles = [dict(img=np.zeros((10, width, 3)), cls=[0]) for width in (30, 20, 10, 40)]
        order, _, _ = arrange(tiles, x=8, y=7, size=5)
        self.assertEqual(order, [2, 0, 1, 3])
