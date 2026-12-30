# SPDX-FileCopyrightText: © 2026 tt-vjepa2 contributors
# SPDX-License-Identifier: Apache-2.0

"""Classify a video clip with V-JEPA 2 on one Tenstorrent chip.

python models/experimental/vjepa2/demo/demo.py --video clip.mp4
"""

import argparse
import time

import torch

import ttnn
from models.experimental.vjepa2.common import CLASSIFIER_CKPT, load_video
from models.experimental.vjepa2.tt import TtVJEPA2Classifier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--ckpt", default=CLASSIFIER_CKPT)
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args()
    from transformers import VJEPA2ForVideoClassification

    ref = VJEPA2ForVideoClassification.from_pretrained(a.ckpt, torch_dtype=torch.float32).eval()
    c = ref.config
    video = load_video(a.video, c.frames_per_clip, c.crop_size)
    device = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    try:
        model = TtVJEPA2Classifier(device, ref.state_dict(), c)
        model(video)  # first call builds the programs
        t0 = time.time()
        logits = model(video)
        dt = time.time() - t0
    finally:
        ttnn.close_mesh_device(device)
    probs = logits.float().softmax(-1)[0]
    for p, i in zip(*probs.topk(a.top)):
        print(f"{p.item():6.3f}  {c.id2label[int(i)]}")
    print(f"{dt:.3f} s for one {c.frames_per_clip}-frame clip")


if __name__ == "__main__":
    main()
