"""Regression tests using synthetic paths and no patient data."""

import json
import unittest
from argparse import Namespace
from importlib.util import find_spec
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from unittest.mock import patch

from medseg_tta.common.privacy import REDACTED, public_options, public_traceback


class PrivacyTests(unittest.TestCase):
    def test_export_keeps_parameters_and_does_not_change_inputs(self):
        args = Namespace(
            data=Path("private_data"),
            weights="private_weights",
            reference="private_reference",
            out=Path("private_out"),
            device="cuda:0",
            stage="adapt",
            evaluate=True,
            lr=0.0001,
            seed=42,
            nested={"api-token": "private_token", "shape": [1, 32, 32]},
        )
        exported = public_options(vars(args))
        self.assertNotIn("private_", json.dumps(exported))
        self.assertEqual(exported["device"], "cuda:0")
        self.assertEqual(exported["stage"], "adapt")
        self.assertEqual(exported["lr"], args.lr)
        self.assertTrue(exported["evaluate"])
        self.assertEqual(exported["seed"], 42)
        self.assertEqual(exported["nested"]["shape"], [1, 32, 32])
        self.assertEqual(args.weights, "private_weights")
        self.assertEqual(args.data, Path("private_data"))
        self.assertEqual(args.nested["api-token"], "private_token")

    def test_filename_and_opaque_path_options(self):
        options = {
            "MEDSEG_MODEL_PATH": "private_model",
            "target_dir": "private_target",
            "source_root": "private_source",
            "secondary_dirname": "private_run",
            "checkpoint": "private_checkpoint",
            "password": "private_value",
            "items": [
                PureWindowsPath("private_dir"),
                r"private_dir\model",
                "private_dir/model",
                "private_model.PTH",
                "private_model.ckpt",
                "private_model.safetensors",
            ],
        }
        exported = public_options(options)
        self.assertNotIn("private_", json.dumps(exported))
        self.assertEqual(exported["items"], [REDACTED] * len(options["items"]))

    def test_traceback_omits_paths_and_source_text(self):
        try:
            raise FileNotFoundError("private_dir/weights.pth")
        except FileNotFoundError as error:
            message = public_traceback(error)
        self.assertIn("FileNotFoundError", message)
        self.assertIn(self._testMethodName, message)
        self.assertNotIn("private_dir", message)
        self.assertNotIn(__file__, message)

    @unittest.skipUnless(
        all(find_spec(m) for m in ("torch", "monai", "PIL")), "install runtime extras"
    )
    def test_dann_writes_safe_config_but_reads_real_arguments(self):
        from medseg_tta.methods.feature_level_alignment.dann.common import binary

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, weights, out = (
                root / "private_data",
                root / "private.pt",
                root / "private_out",
            )
            (data / "image").mkdir(parents=True)
            (data / "image" / "sample.nii").touch()
            argv = [
                "dann",
                "prepare",
                "--weights",
                str(weights),
                "--data",
                str(data),
                "--out",
                str(out),
            ]
            with (
                patch("sys.argv", argv),
                patch.object(binary, "UNet3d"),
                patch.object(binary, "load_weights") as load,
                patch.object(binary, "prepare") as prepare,
            ):
                binary.run("CT")
            load.assert_called_once_with(weights)
            self.assertEqual(prepare.call_args.args[-1].data, data)
            text = (out / "config.json").read_text()
            self.assertNotIn("private", text)
            self.assertNotIn(tmp, text)
            self.assertEqual(json.loads(text)["hd95_unit"], "voxels")
