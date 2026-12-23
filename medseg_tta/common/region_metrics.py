"""Per-case overlap and symmetric surface distances on the prediction grid."""

import csv
import json

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def region(p, y):
    p, y = np.asarray(p, bool), np.asarray(y, bool)
    if p.shape != y.shape or p.ndim not in (2, 3):
        raise ValueError("Expected one pair of matching masks")
    tp = int((p & y).sum())
    fp = int((p & ~y).sum())
    fn = int((~p & y).sum())

    def div(a, b):
        return a / b if b else None

    h = None
    if p.any() and y.any():
        u = p ^ binary_erosion(p)
        v = y ^ binary_erosion(y)
        h = float(
            np.percentile(
                np.concatenate(
                    (distance_transform_edt(~u)[v], distance_transform_edt(~v)[u])
                ),
                95,
            )
        )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "dice": div(2 * tp, 2 * tp + fp + fn),
        "ji": div(tp, tp + fp + fn),
        "sen": div(tp, tp + fn),
        "ppv": div(tp, tp + fp),
        "hd95": h,
    }


def summarize(rows, folder):
    with (folder / "cases.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    out = {}
    for name in dict.fromkeys(r["region"] for r in rows):
        group = [r for r in rows if r["region"] == name]
        stats = {}
        for k in ("dice", "ji", "sen", "ppv", "hd95"):
            vals = [r[k] for r in group if r[k] is not None]
            stats[k] = {
                "n": len(vals),
                "missing": len(group) - len(vals),
                "mean": float(np.mean(vals)) if vals else None,
                "sd": float(np.std(vals)) if vals else None,
            }
        out[name] = stats
    (folder / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    return out
