import math
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from medseg_tta.common.brats import step


def encoder(model):
    return model.encoder if hasattr(model, "encoder") else model.enc


def forward(model, x, *, teacher_only=False):
    blocks, feat = encoder(model)(x)
    decoder = model.decoder if x.ndim == 4 else model.aux_dec1
    if teacher_only:
        with torch.no_grad():
            return decoder(feat, blocks), feat
    return decoder(feat, blocks), feat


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
    frozen = deepcopy(model) if hasattr(model, "encoder") else None
    lr = 1e-5 * min(1.0, 60 / len(ds)) if frozen is not None else 1e-5
    params = []
    for layer in encoder(model).down_path[-2:]:
        layer.requires_grad_(True)
        params.extend(layer.parameters())
    opt = torch.optim.Adam(
        [{"params": params, "lr": lr}, {"params": head.parameters(), "lr": 1e-3}]
    )
    for i, j in enumerate(np.random.default_rng(42).permutation(len(ds))):
        x = image(ds[j])
        opt.zero_grad(set_to_none=True)
        z, feat = forward(model, x, teacher_only=frozen is None)
        with torch.no_grad():
            teacher = (frozen(x) if frozen is not None else z).softmax(1)
        zs, hs = forward(model, x.flip(-1))
        kl = F.kl_div(zs.flip(-1).log_softmax(1), teacher, reduction="none").sum(1)
        if frozen is not None:
            identity = F.kl_div(z.log_softmax(1), teacher, reduction="none").sum(1)
            kl = 0.5 * (kl + identity)
        fg = teacher.argmax(1) > 0
        consistency = (kl.mean() + kl[fg].mean()) * 0.5 if fg.any() else kl.mean()
        ft = (torch.cat([feat, hs]).flatten(2).mean(2) - mu) / sd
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
        h = encoder(model)(image(d))[1].flatten(2).mean(2).squeeze(0).cpu().double()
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
