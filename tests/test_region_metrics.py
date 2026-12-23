import tempfile
import unittest
from pathlib import Path

import numpy as np

from medseg_tta.common.region_metrics import region, summarize


class RegionTests(unittest.TestCase):
    def test_zero_overlap(self):
        result = region([[0, 1]], [[1, 0]])
        for metric in ("dice", "sen", "ppv", "ji"):
            self.assertEqual(result[metric], 0)
        self.assertEqual(result["hd95"], 1)

    def test_partial_overlap(self):
        result = region([[1, 1, 1, 0]], [[0, 0, 1, 1]])
        self.assertAlmostEqual(result["dice"], 0.4)
        self.assertAlmostEqual(result["ji"], 0.25)
        self.assertAlmostEqual(result["sen"], 0.5)
        self.assertAlmostEqual(result["ppv"], 1 / 3)

    def test_empty_prediction(self):
        mask = np.ones((3, 3, 3), dtype=bool)
        rows = [
            dict(case=i, region="WT", **region(p, mask))
            for i, p in enumerate((mask, ~mask))
        ]
        with tempfile.TemporaryDirectory() as tmp:
            stats = summarize(rows, Path(tmp))["WT"]
        for metric in ("dice", "sen", "ji"):
            self.assertEqual(stats[metric]["n"], 2)
            self.assertEqual(stats[metric]["mean"], 0.5)
        for metric in ("ppv", "hd95"):
            self.assertEqual(stats[metric]["missing"], 1)

    def test_surface_distance(self):
        mask = np.ones((31, 31), bool)
        inner = mask.copy()
        inner[12:19, 12:19] = False
        self.assertGreater(region(mask, inner)["hd95"], 0)
        with self.assertRaises(ValueError):
            region(mask[None, None], inner[None, None])
