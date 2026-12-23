"""Small CPU checks for the optional runtime extras."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from medseg_tta.registry import find_method, resolve_entry


class EntryTests(unittest.TestCase):
    def test_registered_scripts_exist(self):
        from medseg_tta.common.legacy import legacy_entry_path

        root = Path(__file__).resolve().parents[1]
        for slug in ("rsa", "dann", "stdr"):
            spec = find_method(slug)
            for dimension, entries in spec.entries_by_dimension.items():
                for entry in entries:
                    wrapper = root / spec.source_dir / dimension / entry
                    self.assertTrue(wrapper.is_file(), str(wrapper))
                    self.assertTrue(legacy_entry_path(spec, dimension, entry).is_file())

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
    def test_mri_calibration(self):
        from medseg_tta.methods.input_level_transformation.stdr.three_d.legacy.tta3d import (
            agreement,
            calibrate,
            select,
        )

        features = np.arange(12)[:, None]
        ids = select(features, np.zeros((1, 1)))
        np.testing.assert_array_equal(ids, [0, 1, 2, 3, 4, 7, 8, 9, 10, 11])
        views = np.zeros((4, 4, 3, 3, 3), dtype=np.float32)
        views[:, 3] = 1
        views[-1, 3] = 0
        views[-1, 0] = 1
        np.testing.assert_allclose(agreement(views), [1, 1, 1, 0])
        with TemporaryDirectory() as tmp:
            for i in ids:
                np.save(Path(tmp) / f"{i}.npy", views)
            weights = calibrate(Path(tmp), ids)
            self.assertAlmostEqual(weights.sum(), 1)
            self.assertGreaterEqual(weights[0], 0.5)
            self.assertLess(weights[-1], weights[1])

    def test_replay_forward(self):
        import torch

        from medseg_tta.methods.feature_level_alignment.dann.common.replay import (
            forward,
        )
        from medseg_tta.models.unet2d import UNet2d
        from medseg_tta.models.unet3d import UNet3d

        for model, shape in [
            (UNet2d(), (1, 1, 32, 32)),
            (UNet3d(), (1, 1, 16, 16, 16)),
        ]:
            model.eval()
            image = torch.randn(*shape)
            z, features = forward(model, image, teacher_only=True)
            self.assertFalse(z.requires_grad)
            self.assertTrue(features.requires_grad)
            with torch.no_grad():
                expected = model(image)
                torch.testing.assert_close(
                    z.softmax(1) if image.ndim == 5 else z, expected
                )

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

        from medseg_tta.methods.feature_level_alignment.dann.common.replay import (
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
