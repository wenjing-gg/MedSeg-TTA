import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from medseg_tta.common.brats import forward, run, step


class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.scale * grad, None


def fit(model, stats, ds, image, device, output):
    mu = stats["mu"].to(device)
    sd = stats["sd"].to(device).clamp_min(1e-4)
    if not torch.isfinite(mu + sd).all():
        raise ValueError("Invalid source statistics")
    head = nn.Sequential(nn.Linear(256, 64), nn.LeakyReLU(), nn.Linear(64, 1)).to(
        device
    )
    model.eval()
    model.requires_grad_(False)
    params = []
    for layer in model.enc.down_path[-2:]:
        layer.requires_grad_(True)
        params.extend(layer.parameters())
    opt = torch.optim.Adam(
        [{"params": params, "lr": 1e-5}, {"params": head.parameters(), "lr": 1e-3}]
    )
    for i, j in enumerate(np.random.default_rng(42).permutation(len(ds))):
        x = image(ds[j])
        opt.zero_grad(set_to_none=True)
        z, feat = forward(model, x)
        with torch.no_grad():
            teacher = z.softmax(1)
        zs, hs = forward(model, x.flip(4))
        kl = F.kl_div(zs.flip(4).log_softmax(1), teacher, reduction="none").sum(1)
        fg = teacher.argmax(1) > 0
        consistency = (kl.mean() + kl[fg].mean()) * 0.5 if fg.any() else kl.mean()
        ft = (torch.cat([feat, hs]).mean((2, 3, 4)) - mu) / sd
        synth = mu + sd * torch.randn((16, 256), device=device)
        src = head((synth - mu) / sd)
        tgt = head(Reverse.apply(ft, math.tanh(5 * (i + 1) / len(ds))))
        adv = 0.5 * (F.softplus(src).mean() + F.softplus(-tgt).mean())
        step(consistency + 0.05 * adv, opt)
        if i % 5 == 0 or i == len(ds) - 1:
            print(
                "SF-DANN variant", i + 1, "kl", consistency.item(), "domain", adv.item()
            )
    torch.save(head.state_dict(), output / "domain_head.pt")


@torch.no_grad()
def prepare(model, ds, image, args):
    stats = torch.zeros(2, 256, dtype=torch.double)
    for d in ds:
        h = model.enc(image(d))[1].mean((2, 3, 4)).squeeze(0).cpu().double()
        stats[0] += h
        stats[1] += h.square()
    mu = stats[0] / len(ds)
    sd = (stats[1] / len(ds) - mu.square()).clamp_min(0).sqrt()
    torch.save(
        {"mu": mu.float(), "sd": sd.float(), "n": len(ds)},
        args.out / "source_moments.pt",
    )


def adapt(model, ds, image, args, ref):
    fit(model, ref, ds, image, args.device, args.out)


if __name__ == "__main__":
    run("SF-DANN with Gaussian feature replay", prepare, adapt)
