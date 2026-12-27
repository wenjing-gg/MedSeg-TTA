from medseg_tta.common.privacy import public_options
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import label
from scipy.spatial.distance import cdist
from torch.nn import functional as F

from medseg_tta.common.region_metrics import region, summarize
from medseg_tta.models.unet2d import UNet2d


def normalize(x):
    return (x - x.mean((2, 3), keepdim=True)) / (x.std((2, 3), keepdim=True) + 1e-8)


def read(path):
    with Image.open(path) as im:
        return (
            np.asarray(
                im.convert("L").resize((256, 256), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            / 255
        )


def features(model, x):
    blocks, latent = model.encoder(normalize(x))
    features = []
    hook = model.decoder.last.register_forward_pre_hook(
        lambda _, args: features.append(args[0])
    )
    try:
        logits = model.decoder(latent, blocks)
    finally:
        hook.remove()
    p = logits.softmax(1)[:, :1]
    v = F.max_pool2d(features[0].mean(1, keepdim=True) * p, 16) / p.mean(
        (2, 3), keepdim=True
    ).clamp_min(1e-8)
    return v.flatten(1)


def views(model, x):
    predictions = []
    for gamma in (1.0, 0.8, 1.25):
        im = normalize(x.pow(gamma))
        for flip in (False, True):
            p = model(im.flip(3) if flip else im).softmax(1)[:, 1]
            predictions.append(p.flip(2) if flip else p)
    return torch.stack(predictions, 1)


def calibrate(vectors, centers, p):
    if len(p) < 10:
        raise ValueError("Need at least 10 target images")
    if (
        not np.isfinite(p).all()
        or not np.isfinite(vectors).all()
        or not np.isfinite(centers).all()
    ):
        raise ValueError("Nonfinite features or predictions")
    distances = cdist(vectors, centers, "sqeuclidean").min(1) / centers.shape[1]
    order = np.argsort(distances)
    ids = np.r_[order[:5], order[-5:]]
    mask = p[ids] > 0.7
    consensus = np.median(p[ids], axis=1, keepdims=True) > 0.7
    total = mask.sum((2, 3)) + consensus.sum((2, 3))
    score = 2 * (mask & consensus).sum((2, 3)) / np.maximum(total, 1)
    w = np.exp((score.mean(0) - 1) / 0.05)
    w *= 0.5 / w.sum()
    w[0] += 0.5
    return ids, w


def largest(mask):
    components, n = label(mask, structure=np.ones((3, 3)))
    if not n:
        return mask
    return components == 1 + np.argmax(np.bincount(components.ravel())[1:])


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description='STDR-inspired fundus variant with frozen weights and near/far view calibration.')
    parser.add_argument("stage", choices=["prepare", "adapt"])
    for name in ("data", "out", "weights"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    target = args.stage == "adapt"
    if target and not args.reference:
        parser.error("adapt requires --reference")
    if not target and (args.evaluate or args.reference):
        parser.error("--reference and --evaluate are target-only")
    files = sorted((args.data / "image").glob("*.tif"))
    if len(files) < (10 if target else 30):
        parser.error(
            "Expected at least 10 target or 30 source TIFF images under image/"
        )
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = UNet2d()
    with torch.serialization.safe_globals(
        [
            np.core.multiarray.scalar,
            np.dtype,
            type(np.dtype("float64")),
            type(np.dtype("float32")),
        ]
    ):
        ck = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(ck.get("model_state_dict", ck))
    model.to(args.device).eval()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(
        json.dumps(
            dict(
                public_options(vars(args)),
                variant="STDR fundus",
                hd95_unit="grid pixels",
                threshold=0.7,
            ),
            default=str,
            indent=2,
        )
    )
    vectors = []
    probabilities = []
    for i in range(0, len(files), 8):
        x = torch.from_numpy(np.stack([read(f) for f in files[i : i + 8]]))[:, None].to(
            args.device
        )
        vectors.append(features(model, x).cpu().numpy())
        if target:
            probabilities.append(views(model, x).cpu().numpy())
    vectors = np.concatenate(vectors)
    if not target:
        from sklearn.cluster import KMeans

        centers = (
            KMeans(n_clusters=30, random_state=42, n_init=10)
            .fit(vectors)
            .cluster_centers_
        )
        np.save(args.out / "centers.npy", centers)
        return
    p = np.concatenate(probabilities)
    ids, w = calibrate(vectors, np.load(args.reference, allow_pickle=False), p)
    pred = np.stack([largest(m) for m in np.einsum("bvhw,v->bhw", p, w) > 0.7])
    np.savez_compressed(
        args.out / "predictions.npz",
        pred=pred,
        ids=ids,
        weights=w,
        names=[f.name for f in files],
    )
    if args.evaluate:
        rows = []
        for f, m in zip(files, pred):
            with Image.open(args.data / "mask" / (f.stem + "-1.tif")) as im:
                y = (
                    np.asarray(
                        im.convert("L").resize((256, 256), Image.Resampling.NEAREST)
                    )
                    > 127
                )
            rows.append(dict(case=f.name, region="fundus", **region(m, y)))
        summarize(rows, args.out)


if __name__ == "__main__":
    main()
