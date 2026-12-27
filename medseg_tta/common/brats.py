"""Strict BraTS MRI reader and case-level evaluation, Testfit grid."""

from medseg_tta.common.privacy import public_options
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai import transforms as T

from ..models.unet3d import UNet3d
from .region_metrics import region, summarize

CHANNELS = ("t1c", "t1n", "t2w", "t2f")


def cases(root, domain, expected=None):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    if domain == "GLI" and (root / "train").is_dir():
        root = root / "train"
    ids = {}
    for d in sorted(root.rglob("BraTS-" + domain + "-*")):
        if not d.is_dir():
            continue
        if d.name in ids:
            raise ValueError(f"duplicate case: {d.name}")
        for seq in CHANNELS:
            path = file(d, seq)
            if not path.is_file():
                raise FileNotFoundError(path)
        ids[d.name] = d
    if not ids or (expected is not None and len(ids) != expected):
        raise ValueError(
            f"{domain}: found {len(ids)}, expected {expected or 'nonempty'}"
        )
    return list(ids.values())


def file(d, seq):
    return d / (d.name + "-" + seq + ".nii.gz")


def volume(d, seq, ref):
    obj = nib.load(str(file(d, seq)))
    if (
        len(obj.shape) != 3
        or ref.shape != obj.shape
        or not np.allclose(ref.affine, obj.affine, atol=1e-4)
    ):
        raise ValueError(f"{d.name}/{seq}: inconsistent shape or affine")
    a = obj.get_fdata(dtype=np.float32)
    if not np.isfinite(a).all() or not np.any(a):
        raise ValueError(f"{d.name}/{seq}: nonfinite or empty")
    return a


def read(d, part, size=128, pad=218):
    # Separate modes keep target annotations out of adaptation.
    ref = nib.load(str(file(d, "t1c")))
    lab = part == "label"
    if part not in ("image", "label"):
        raise ValueError(part)
    if lab:
        y = volume(d, "seg", ref)
        if not np.isin(y, [0, 1, 2, 3]).all() or not y.any():
            raise ValueError(f"{d.name}: expected nonempty labels in 0..3")
        a = y[None]
    else:
        a = np.stack([volume(d, s, ref) for s in CHANNELS])
    ops = [
        T.SpatialPad((pad,) * 3, method="symmetric", mode="constant"),
        T.Resize((size,) * 3, mode="nearest" if lab else "trilinear"),
    ]
    if not lab:
        ops.append(T.NormalizeIntensity(nonzero=True, dtype=np.float32))
    x = T.Compose(ops)(a).as_tensor()
    if not torch.isfinite(x).all() or not torch.any(x):
        raise ValueError(f"{d.name}: invalid after transform")
    return x[0].long() if lab else x.float()


def evaluate(ds, folder):
    rows = []
    for d in ds:
        y = read(d, "label").numpy()
        with np.load(folder / (d.name + ".npz")) as z:
            p = z["pred"]
        if p.shape != y.shape or not np.isin(p, [0, 1, 2, 3]).all():
            raise ValueError(d.name)
        for name, labels in [("ET", [3]), ("TC", [1, 3]), ("WT", [1, 2, 3])]:
            rows.append(
                dict(
                    case=d.name,
                    region=name,
                    **region(np.isin(p, labels), np.isin(y, labels)),
                )
            )
    return summarize(rows, folder)


def forward(model, x):
    blocks, feat = model.enc(x)
    return model.aux_dec1(feat, blocks), feat


def step(loss, opt):
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite loss")
    loss.backward()
    for group in opt.param_groups:
        torch.nn.utils.clip_grad_norm_(group["params"], 5.0, error_if_nonfinite=True)
    opt.step()


def run(description, prepare, adapt, *, diffusion=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("stage", choices=["prepare", "adapt"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--evaluate", action="store_true")
    if diffusion:
        parser.add_argument("--epochs", type=int, default=20)
        parser.add_argument("--max-steps", type=int)
    args = parser.parse_args()
    if args.stage == "adapt" and not args.reference:
        parser.error("adapt requires --reference")
    if args.stage == "prepare" and (args.reference or args.evaluate):
        parser.error("--reference and --evaluate are target-only")
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    ds = cases(args.data, "GLI" if args.stage == "prepare" else "SSA")
    model = UNet3d(in_chns=4, n_classes=4)
    model.load_state_dict(
        torch.load(args.weights, map_location="cpu", weights_only=True)
    )
    model.to(args.device).eval()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(
        json.dumps(
            dict(public_options(vars(args)), variant=description, seed=42, hd95_unit="grid voxels"),
            default=str,
            indent=2,
        )
    )

    def image(d):
        return read(d, "image").unsqueeze(0).to(args.device)

    if args.stage == "prepare":
        prepare(model, ds, image, args)
        return
    ref = torch.load(args.reference, map_location="cpu", weights_only=True)
    adapt(model, ds, image, args, ref)
    torch.save(model.state_dict(), args.out / "adapted.pt")
    model.eval()
    with torch.no_grad():
        for d in ds:
            p = model(image(d))
            if not torch.isfinite(p).all():
                raise FloatingPointError(d.name)
            np.savez_compressed(
                args.out / (d.name + ".npz"), pred=p.argmax(1)[0].byte().cpu().numpy()
            )
    if args.evaluate:
        evaluate(ds, args.out)
