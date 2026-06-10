import numpy as np
import torch
import torch.nn.functional as F
import scipy.ndimage
from skimage.measure import label
import math
import numpy as np
from skimage.measure import label
from scipy.spatial import Delaunay
import nibabel as nb
import os

def cnh_loss(probs):
    device = probs.device
    pred_labels = torch.argmax(probs, dim=1)

    binary_mask = (pred_labels != 0).float()

    is_3d = (binary_mask.dim() == 5)
    
    mask_np = binary_mask[0].cpu().numpy().astype(np.int32)

    if is_3d:
        labeled_mask_np, num_regions = label(mask_np, connectivity=3, return_num=True)
    else:
        labeled_mask_np, num_regions = label(mask_np, connectivity=2, return_num=True)

    if num_regions == 0:
        return torch.tensor(0.0, device=device, requires_grad=True)

    all_regions = []
    region_sizes = []

    for region_id in range(1, num_regions + 1):
        coords = np.where(labeled_mask_np == region_id)
        
        if is_3d:
            coords_tensor = tuple(torch.tensor(c, device=device, dtype=torch.long) for c in coords)
            labels_in_region = pred_labels[0][coords_tensor]
            probs_in_region = probs[0, labels_in_region, coords_tensor[0], coords_tensor[1], coords_tensor[2]]
        else:
            coords_tensor = tuple(torch.tensor(c, device=device, dtype=torch.long) for c in coords[:2])
            labels_in_region = pred_labels[0][coords_tensor]
            probs_in_region = probs[0, labels_in_region, coords_tensor[0], coords_tensor[1]]

        avg_prob = torch.mean(probs_in_region)
        size = probs_in_region.numel()
        region_sizes.append(size)
        all_regions.append({'coords': coords_tensor, 'avg_prob': avg_prob, 'size': size})

    total_size = sum(region_sizes)
    largest_size = max(region_sizes)
    largest_ratio = largest_size / (total_size + 1e-6)
    alpha = 0.01 + 0.06 * largest_ratio

    for r in all_regions:
        r['credibility'] = r['avg_prob'] * (r['size'] ** alpha)

    center_region = max(all_regions, key=lambda x: x['credibility'])

    total_size_tensor = torch.tensor(total_size, dtype=torch.float32, device=device)
    total_credibility_tensor = torch.tensor(0.0, device=device)

    for r in all_regions:
        if r is not center_region:
            total_credibility_tensor += r['credibility']

    center_size_tensor = torch.tensor(center_region['size'], dtype=torch.float32, device=device)
    loss_tu = (1 - center_size_tensor / total_size_tensor) * total_credibility_tensor
    return loss_tu

def ih_loss(
    logits: torch.Tensor,
    window_size: int = 3,
    reduction: str = "mean",
    eps: float = 1e-8,
) -> torch.Tensor:
    assert logits.dim() in [4, 5], "logits must be either (B, C, H, W) or (B, C, D, H, W)"
    B, C, *spatial_dims = logits.shape
    assert C >= 2, "C must be >= 2 with channel 0 as background"
    assert window_size % 2 == 1, "window_size must be an odd number"
    
    is_3d = len(spatial_dims) == 3
    if is_3d:
        D, H, W = spatial_dims
    else:
        D, H, W = [1] + spatial_dims
    
    probs = F.softmax(logits, dim=1)
    bg = probs[:, 0:1]
    fg = probs[:, 1:]

    fg_max, _ = fg.max(dim=1, keepdim=True)

    diff_pos = F.relu(bg - fg_max)

    k = window_size
    pad = k // 2
    kernel_shape = (1, 1, k, k, k) if is_3d else (1, 1, k, k)
    kernel = torch.ones(kernel_shape, device=logits.device, dtype=logits.dtype)
    
    if is_3d:
        neighborhood_sum = F.conv3d(diff_pos, kernel, bias=None, stride=1, padding=pad)
    else:
        neighborhood_sum = F.conv2d(diff_pos.squeeze(2), kernel.squeeze(2), bias=None, stride=1, padding=pad)

    if reduction == "mean":
        loss = neighborhood_sum.mean()
    elif reduction == "sum":
        loss = neighborhood_sum.sum()
    else:
        raise ValueError("reduction must be 'mean' or 'sum'")
    
    return loss
