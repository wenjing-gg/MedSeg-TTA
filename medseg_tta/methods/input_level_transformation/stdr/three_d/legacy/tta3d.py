from medseg_tta.common.privacy import public_options
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.spatial.distance import cdist

from medseg_tta.common.brats import cases, evaluate, read
from medseg_tta.models.unet3d import UNet3d

VIEWS = ((), (2,), (3,), (2, 3))
REGIONS = ((3,), (1, 3), (1, 2, 3))


def anchors(features):
    from sklearn.cluster import KMeans

    if len(features) < 30:
        raise ValueError("Need at least 30 source scans")
    return (
        KMeans(n_clusters=30, random_state=42, n_init=10).fit(features).cluster_centers_
    )


def select(features, centers):
    if len(features) < 10:
        raise ValueError("Need at least 10 target scans")
    if not np.isfinite(features).all() or not np.isfinite(centers).all():
        raise ValueError("Nonfinite features")
    order = np.argsort(cdist(features, centers, "sqeuclidean").min(1))
    return np.r_[order[:5], order[-5:]]


def agreement(probs):
    predictions = probs.argmax(1)
    consensus = np.median(probs, axis=0).argmax(0)
    scores = []
    for labels in REGIONS:
        masks = np.isin(predictions, labels).reshape(len(probs), -1)
        truth = np.isin(consensus, labels).reshape(-1)
        total = masks.sum(1) + truth.sum()
        scores.append(2 * (masks & truth).sum(1) / np.maximum(total, 1))
    return np.mean(scores, axis=0)


def calibrate(cache, ids):
    reliability = np.mean(
        [agreement(np.load(cache / f"{i}.npy", mmap_mode="r")) for i in ids], axis=0
    )
    w = np.exp((reliability - 1) / 0.05)
    w *= 0.5 / w.sum()
    w[0] += 0.5
    return w


@torch.no_grad()
def collect(model, ds, device, cache=None):
    vectors = []
    for i, d in enumerate(ds):
        x = read(d, "image")[None].to(device)
        blocks, feat = model.enc(x)
        vectors.append(feat.flatten(2).mean(2)[0].cpu().numpy())
        if cache is not None:
            identity = model.aux_dec1(feat, blocks).softmax(1)
            del blocks, feat
            views = [identity[0].cpu().numpy()]
            for axes in VIEWS[1:]:
                views.append(model(x.flip(axes)).flip(axes)[0].cpu().numpy())
            probs = np.stack(views)
            if not np.isfinite(probs).all():
                raise FloatingPointError(d.name)
            np.save(cache / f"{i}.npy", probs)
        if (i + 1) % 10 == 0:
            print("Scans processed", i + 1, flush=True)
    return np.stack(vectors)


def predict(ds, features, centers, cache, out):
    ids = select(features, centers)
    w = calibrate(cache, ids)
    np.savez(out / "calibration.npz", selected=[ds[i].name for i in ids], weights=w)
    for i, d in enumerate(ds):
        probs = np.load(cache / f"{i}.npy", mmap_mode="r")
        pred = np.einsum("v,vcdhw->cdhw", w, probs).argmax(0).astype(np.uint8)
        np.savez_compressed(out / (d.name + ".npz"), pred=pred)


def main():
    parser = argparse.ArgumentParser(description='STDR variant for multiclass MRI with source anchors and calibrated mirror views.')
    parser.add_argument("stage", choices=["prepare", "adapt"])
    for name in ("data", "weights", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    target = args.stage == "adapt"
    if target and not args.reference:
        parser.error("adapt requires --reference")
    if not target and (args.reference or args.evaluate):
        parser.error("--reference and --evaluate are target-only")
    ds = cases(args.data, "SSA" if target else "GLI")
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = UNet3d(4, 4)
    model.load_state_dict(
        torch.load(args.weights, map_location="cpu", weights_only=True)
    )
    model.to(args.device).eval()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(
        json.dumps(
            dict(public_options(vars(args)), variant="STDR MRI", seed=42, hd95_unit="grid voxels"),
            default=str,
            indent=2,
        )
    )
    if not target:
        np.save(args.out / "centers.npy", anchors(collect(model, ds, args.device)))
        return
    centers = np.load(args.reference, allow_pickle=False)
    with TemporaryDirectory(dir=args.out) as temp:
        cache = Path(temp)
        vectors = collect(model, ds, args.device, cache)
        predict(ds, vectors, centers, cache, args.out)
    if args.evaluate:
        evaluate(ds, args.out)


if __name__ == "__main__":
    main()
