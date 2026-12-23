"""Small CPU checks for the optional runtime extras."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from medseg_tta.registry import find_method, resolve_entry


class EntryTests(unittest.TestCase):
    def test_entrypoints(self):
        for method in ("rsa", "dann"):
            self.assertEqual(
                resolve_entry(find_method(method), "tta3dMRI.py"),
                ("three_d", "tta3dMRI.py"),
            )
        self.assertEqual(
            resolve_entry(find_method("stdr"), "tta2d.py"), ("two_d", "tta2d.py")
        )


@unittest.skipUnless(
    all(find_spec(m) for m in ("torch", "monai", "PIL")), "install runtime extras"
)
class VariantTests(unittest.TestCase):
    def test_unlabeled_case(self):
        from medseg_tta.common.brats import CHANNELS, cases, file

        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "BraTS-SSA-00001-000"
            folder.mkdir()
            for channel in CHANNELS:
                file(folder, channel).touch()
            self.assertEqual(cases(tmp, "SSA"), [folder])

    def test_dann_reverse(self):
        import torch

        from medseg_tta.methods.feature_level_alignment.dann.three_d.legacy.tta3dMRI import (
            Reverse,
        )

        x = torch.ones(1, requires_grad=True)
        Reverse.apply(x, 0.4).sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([-0.4]))

    def test_rsa_background(self):
        import torch

        from medseg_tta.methods.input_level_transformation.rsa.three_d.legacy.tta3dMRI import (
            NoiseUNet,
            translate,
        )

        image = torch.ones(1, 4, 8, 8, 8)
        image[:, :, :, 0] = 0
        result = translate(NoiseUNet().eval(), image, 80, 2)
        self.assertEqual(image.shape, result.shape)
        self.assertTrue(torch.isfinite(result).all())
        self.assertEqual(result[:, :, :, 0].count_nonzero().item(), 0)

    def test_fundus_calibration(self):
        from medseg_tta.methods.input_level_transformation.stdr.two_d.legacy.tta2d import (
            calibrate,
            largest,
        )

        features = np.arange(12)[:, None]
        ids, w = calibrate(features, np.zeros((1, 1)), np.zeros((12, 6, 4, 4)))
        np.testing.assert_array_equal(ids, [0, 1, 2, 3, 4, 7, 8, 9, 10, 11])
        self.assertAlmostEqual(w.sum(), 1)
        self.assertGreaterEqual(w[0], 0.5)
        x = np.eye(4, dtype=bool)
        x[0, 3] = 1
        np.testing.assert_array_equal(largest(x), np.eye(4, dtype=bool))
