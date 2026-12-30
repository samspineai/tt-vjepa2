# SPDX-FileCopyrightText: © 2026 tt-vjepa2 contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers: checkpoints, video loading, a synthetic test clip, correlation."""

import os

import torch

CLASSIFIER_CKPT = os.environ.get("VJEPA2_CLS_CKPT", "facebook/vjepa2-vitl-fpc16-256-ssv2")
BASE_CKPT = os.environ.get("VJEPA2_CKPT", "facebook/vjepa2-vitl-fpc64-256")
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def synthetic_video(frames, size, seed=0):
    """A smooth moving pattern, normalized like a real clip: [1, frames, 3, size, size]."""
    g = torch.Generator().manual_seed(seed)
    base = torch.nn.functional.interpolate(
        torch.rand(1, 3, 12, 12, generator=g), size=(size * 2, size * 2), mode="bicubic", align_corners=False
    ).clamp(0, 1)[0]
    out = []
    for t in range(frames):
        dx, dy = int(size * 0.5 * t / frames), int(size * 0.3 * t / frames)
        out.append(base[:, dy : dy + size, dx : dx + size])
    v = torch.stack(out)
    return ((v - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)).unsqueeze(0)


def load_video(path, frames, size):
    """Evenly spaced frames, short side resized to size, center crop: [1, frames, 3, size, size]."""
    import av
    import torch.nn.functional as F

    c = av.open(path)
    fr = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    c.close()
    idx = torch.linspace(0, len(fr) - 1, frames).round().long().tolist()
    v = torch.stack([torch.from_numpy(fr[i]) for i in idx]).permute(0, 3, 1, 2).float() / 255
    h, w = v.shape[-2:]
    s = size / min(h, w)
    v = F.interpolate(
        v, size=(max(size, round(h * s)), max(size, round(w * s))), mode="bilinear", align_corners=False, antialias=True
    )
    h, w = v.shape[-2:]
    t, l = (h - size) // 2, (w - size) // 2
    v = v[:, :, t : t + size, l : l + size]
    return ((v - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)).unsqueeze(0)
