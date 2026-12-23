import sys
from pathlib import Path

if __name__ == "__main__":
    from medseg_tta.registry import find_method

    folder = Path(__file__).resolve().parent
    wrapper = folder.parents[5] / find_method("rsa").source_dir / "three_d"
    sys.path[:] = [
        item for item in sys.path if Path(item).resolve() not in (folder, wrapper)
    ]

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from medseg_tta.common.brats import forward, run, step


def block(a, b):
    return nn.Sequential(
        nn.Conv3d(a, b, 3, padding=1),
        nn.GroupNorm(4, b),
        nn.SiLU(),
        nn.Conv3d(b, b, 3, padding=1),
        nn.GroupNorm(4, b),
        nn.SiLU(),
    )


class NoiseUNet(nn.Module):

    def __init__(self):
        super().__init__()
        self.inp = block(4, 16)
        self.down = block(16, 32)
        self.mid = block(32, 64)
        self.up = block(96, 32)
        self.out = nn.Sequential(block(48, 16), nn.Conv3d(16, 4, 1))
        self.time = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 112))
        self.register_buffer(
            "abar", (1 - torch.linspace(0.0001, 0.02, 1000)).cumprod(0)
        )

    def forward(self, x, t):
        angle = t[:, None] * torch.exp(
            torch.arange(8, device=x.device) * (-math.log(10000) / 7)
        )
        e = self.time(torch.cat([angle.sin(), angle.cos()], 1))[:, :, None, None, None]
        a = self.inp(x) + e[:, :16]
        b = self.down(F.avg_pool3d(a, 2)) + e[:, 16:48]
        c = self.mid(F.avg_pool3d(b, 2)) + e[:, 48:]

        def merge(u, v):
            return torch.cat(
                [
                    F.interpolate(
                        u, size=v.shape[2:], mode="trilinear", align_corners=False
                    ),
                    v,
                ],
                1,
            )

        return self.out(merge(self.up(merge(c, b)), a))


@torch.no_grad()
def translate(net, x, start, steps):
    a = net.abar[start]
    z = a.sqrt() * x + (1 - a).sqrt() * torch.randn_like(x)
    times = np.linspace(start, 0, steps, dtype=int)
    for i, t in enumerate(times):
        a = net.abar[t]
        b = net.abar[times[i + 1]] if i + 1 < len(times) else 1.0
        eps = net(z, torch.tensor([t], device=x.device))
        clean = (z - (1 - a).sqrt() * eps) / a.sqrt()
        z = b**0.5 * clean + (1 - b) ** 0.5 * eps
    return z.masked_fill(x == 0, 0)


@torch.no_grad()
def select(model, net, x, steps):
    anchor = model(x)
    best = None
    for start in (80, 160):
        images = [translate(net, x, start, steps) for _ in range(2)]
        p, q = [model(a) for a in images]
        mean = 0.5 * (p + q)
        fg = (mean.argmax(1) > 0) | (anchor.argmax(1) > 0)
        if not fg.any() or not (mean.argmax(1) > 0).any():
            continue
        cost = (
            ((p - q).square().mean(1) + 0.25 * (mean - anchor).square().mean(1))[fg]
            .mean()
            .item()
        )
        if best is None or cost < best[0]:
            best = (cost, start, 0.5 * (images[0] + images[1]), mean)
    return best


def rsa(model, net, tgt, get, steps, lr, folder):
    net.eval()
    model.eval()
    stage = folder / "selected"
    stage.mkdir()
    selected = []
    for i, d in enumerate(tgt):
        best = select(model, net, get(d), steps)
        if best is None:
            continue
        cost, start, x, p = best
        conf, y = p.max(1)
        keep = conf >= 0.9
        if not (keep & (y > 0)).any():
            continue
        torch.save(
            (x.half().cpu(), y.byte().cpu(), keep.cpu()), stage / (d.name + ".pt")
        )
        selected.append((d.name, start, cost))
        print("RSA selected", i, start, cost, flush=True)
    if not selected:
        raise RuntimeError("No reliable foreground pseudo-labels")
    import json

    (folder / "selection.json").write_text(json.dumps(selected, indent=2))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for name, _, _ in selected:
        x, y, keep = torch.load(
            stage / (name + ".pt"),
            map_location=next(model.parameters()).device,
            weights_only=True,
        )
        opt.zero_grad(set_to_none=True)
        logits, _ = forward(model, x.float())
        y = y.long()
        ce = F.cross_entropy(logits, y, reduction="none")
        fg = keep & (y > 0)
        loss = 0.5 * ce[fg].mean() + 0.5 * ce[keep].mean()
        step(loss, opt)


def prepare_diffusion(model, ds, image, args):
    if args.epochs < 1 or (args.max_steps is not None and args.max_steps < 1):
        raise ValueError("Expected positive training length")
    dev = args.device
    net = NoiseUNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, foreach=False)
    rng = np.random.default_rng(42)
    for epoch in range(args.epochs):
        order = (
            np.random.default_rng(42 + epoch).permutation(len(ds))
            if epoch
            else np.concatenate(
                [
                    rng.permutation(np.arange(j, min(j + 16, len(ds))))
                    for j in range(0, len(ds), 16)
                ]
            )
        )
        for k, i in enumerate(order):
            j = epoch * len(ds) + k
            x = image(ds[i])
            gen = torch.Generator().manual_seed(70000 + j)
            starts = torch.randint(65, (2, 3), generator=gen).tolist()
            clean = torch.stack(
                [x[0, :, u : u + 64, v : v + 64, w : w + 64] for u, v, w in starts]
            )
            t = torch.randint(1000, (2,), generator=gen).to(dev)
            alpha = net.abar[t, None, None, None, None]
            eps = torch.randn(clean.shape, generator=gen).to(dev)
            opt.zero_grad(set_to_none=True)
            pred = net(alpha.sqrt() * clean + (1 - alpha).sqrt() * eps, t)
            loss = torch.nn.functional.mse_loss(pred, eps)
            step(loss, opt)

            if (j + 1) % 50 == 0:
                print("step", j + 1, loss.item(), flush=True)
            if j + 1 == args.max_steps or k + 1 == len(ds):
                tmp = args.out / "noise.tmp"
                torch.save({"state": net.state_dict(), "step": j + 1}, tmp)
                tmp.replace(args.out / "noise.pt")
                if j + 1 == args.max_steps:
                    return


def adapt(model, ds, image, args, ref):
    net = NoiseUNet()
    net.load_state_dict(ref["state"])
    rsa(model, net.to(args.device), ds, image, 10, 1e-5, args.out)


if __name__ == "__main__":
    run("RSA 3D diffusion variant", prepare_diffusion, adapt, diffusion=True)
