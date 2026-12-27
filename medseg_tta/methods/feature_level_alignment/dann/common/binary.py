from medseg_tta.common.privacy import public_options
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from monai import transforms as T
from PIL import Image

from medseg_tta.common.region_metrics import region, summarize
from medseg_tta.models.unet2d import UNet2d
from medseg_tta.models.unet3d import UNet3d

from .replay import adapt, prepare


def ultrasound(path, mask=False):
    with Image.open(path) as im:
        mode = Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR
        a = np.asarray(im.convert("L").resize((256, 256), mode), dtype=np.float32)
    if mask:
        return a > 127
    x = torch.from_numpy(a / 255)
    return ((x - x.mean()) / (x.std() + 1e-8))[None, None]


def ct(path, mask=None):
    data = {"image": str(path)}
    if mask is not None:
        data["label"] = str(mask)
    keys = list(data)
    transforms = T.Compose(
        [
            T.LoadImaged(keys, ensure_channel_first=True),
            T.Orientationd(keys, axcodes="RAS"),
            T.Spacingd(
                keys, pixdim=(1, 1, 1), mode=("bilinear", "nearest")[: len(keys)]
            ),
            T.ScaleIntensityRanged("image", -200, 400, 0.0, 1.0, clip=True),
            T.CropForegroundd(keys, source_key="image"),
            T.Resized(keys, (128,) * 3, mode=("trilinear", "nearest")[: len(keys)]),
            T.NormalizeIntensityd("image", nonzero=True),
        ]
    )
    sample = transforms(data)
    if mask is not None:
        return sample["label"][0].numpy() == 1
    return sample["image"].as_tensor()[None]


def load_weights(path):
    with torch.serialization.safe_globals(
        [
            np.core.multiarray.scalar,
            np.dtype,
            type(np.dtype("float64")),
            type(np.dtype("float32")),
        ]
    ):
        ck = torch.load(path, map_location="cpu", weights_only=True)
    return ck.get("model_state_dict", ck)


@torch.no_grad()
def predict(model, files, image):
    preds = []
    for path in files:
        output = model(image(path))
        if not torch.isfinite(output).all():
            raise FloatingPointError(path.name)
        preds.append(output.argmax(1)[0].cpu().numpy().astype(bool))
    return np.stack(preds)


def run(modality):
    is_ct = modality == "CT"
    parser = argparse.ArgumentParser(description=f"SF-DANN {modality}")
    parser.add_argument("stage", choices=["prepare", "adapt"])
    for arg in ("data", "weights", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.stage == "adapt" and not args.reference:
        parser.error("adapt requires --reference")
    if args.stage == "prepare" and (args.reference or args.evaluate):
        parser.error("--reference and --evaluate are target-only")
    extensions = (".nii.gz", ".nii") if is_ct else (".png", ".jpg", ".jpeg")
    files = sorted(
        f
        for f in (args.data / "image").iterdir()
        if f.name.lower().endswith(extensions)
    )
    if not files:
        raise ValueError("No images found")
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = UNet3d() if is_ct else UNet2d()
    model.load_state_dict(load_weights(args.weights))
    model.to(args.device).eval()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(
        json.dumps(
            dict(
                public_options(vars(args)),
                variant="SF-DANN",
                modality=modality,
                seed=42,
                hd95_unit="voxels" if is_ct else "pixels",
            ),
            default=str,
            indent=2,
        )
    )
    cache = {}

    def image(f):
        if args.stage == "prepare":
            return (ct(f) if is_ct else ultrasound(f)).to(args.device)
        if f not in cache:
            cache[f] = ct(f) if is_ct else ultrasound(f)
        return cache[f].to(args.device)

    if args.stage == "prepare":
        prepare(model, files, image, args)
        return
    ref = torch.load(args.reference, map_location="cpu", weights_only=True)
    before = predict(model, files, image) if args.evaluate else None
    adapt(model, files, image, args, ref)
    torch.save(model.state_dict(), args.out / "adapted.pt")
    pred = predict(model, files, image)
    np.savez_compressed(
        args.out / "predictions.npz", names=[f.name for f in files], pred=pred
    )
    if args.evaluate:
        rows = []
        for i, f in enumerate(files):
            mask = args.data / "mask" / f.name
            truth = ct(f, mask) if is_ct else ultrasound(mask, True)
            for name, output in [("baseline", before), ("adapted", pred)]:
                rows.append(dict(case=f.name, region=name, **region(output[i], truth)))
        summarize(rows, args.out)
