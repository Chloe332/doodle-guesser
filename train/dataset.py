"""Loading the splits and training-time augmentation.

Augmentation runs on whole batches on the GPU/MPS (one affine_grid + grid_sample call)
instead of per-image torchvision transforms, which would be the bottleneck on a laptop.
It applies exactly what the plan asks for:
  - random rotation +/-15 deg, scale 0.9-1.1, shift up to 2 px
  - occasional stroke thickening (3x3 max-pool = dilation) or thinning (erosion)
These mimic how real users' drawings differ from the dataset: position, size, pen width.
"""
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_classes():
    with open(os.path.join(ROOT, "classes.txt")) as f:
        return [line.strip() for line in f if line.strip()]


def load_splits(device):
    """Returns {'train': (x, y), 'val': ..., 'test': ...}; x is float32 in [0,1], shape (N,1,28,28)."""
    d = np.load(os.path.join(ROOT, "data", "splits.npz"))
    out = {}
    for k in ("train", "val", "test"):
        x = torch.from_numpy(d[f"x_{k}"]).view(-1, 1, 28, 28)
        y = torch.from_numpy(d[f"y_{k}"])
        # Keep uint8 on device (4x less memory); convert per batch.
        out[k] = (x.to(device), y.to(device))
    return out


def to_float(xb):
    return xb.float().div_(255.0)


def augment(x, max_rot=15.0, scale=(0.9, 1.1), max_shift_px=2.0, p_thick=0.15, p_thin=0.15):
    """x: float (B,1,28,28) in [0,1]. Returns an augmented batch of the same shape."""
    b, dev = x.shape[0], x.device
    ang = (torch.rand(b, device=dev) * 2 - 1) * math.radians(max_rot)
    s = torch.empty(b, device=dev).uniform_(*scale)
    # affine_grid works in normalised coords [-1, 1]: 1 px = 2/28.
    t = (torch.rand(b, 2, device=dev) * 2 - 1) * (max_shift_px * 2 / 28)
    cos, sin = torch.cos(ang) / s, torch.sin(ang) / s  # inverse map: output -> input
    theta = torch.stack([
        torch.stack([cos, -sin, t[:, 0]], 1),
        torch.stack([sin, cos, t[:, 1]], 1),
    ], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    r = torch.rand(b, 1, 1, 1, device=dev)
    # 2x2 dilation/erosion changes stroke width by ~1 px (3x3 would double a 2 px stroke).
    padded = F.pad(x, (0, 1, 0, 1))
    thick = F.max_pool2d(padded, 2, 1)
    thin = -F.max_pool2d(-padded, 2, 1)
    x = torch.where(r < p_thick, thick, x)
    x = torch.where((r >= p_thick) & (r < p_thick + p_thin), torch.maximum(thin, 0.6 * x), x)
    return x.clamp_(0, 1)
