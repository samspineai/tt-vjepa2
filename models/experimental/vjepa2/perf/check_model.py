# SPDX-FileCopyrightText: © 2026 tt-vjepa2 contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Encoder + predictor of a V-JEPA 2 base checkpoint (VJEPA2Model) against the transformers reference. One chip."""
import argparse, json, sys, time
import torch, ttnn
from transformers import VJEPA2Model
from models.experimental.vjepa2.tt import TtVJEPA2Encoder, TtVJEPA2Predictor
from models.experimental.vjepa2.perf.check_cls import load_video, pcc

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--video", default=None); ap.add_argument("--out", default=None)
    ap.add_argument("--frames", type=int, default=None); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--skip-full", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(0)
    ref = VJEPA2Model.from_pretrained(a.ckpt, torch_dtype=torch.float32).eval()
    c = ref.config
    frames = a.frames or c.frames_per_clip
    if a.video:
        vid = load_video(a.video, frames, c.crop_size, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    else:
        vid = torch.randn(1, frames, 3, c.crop_size, c.crop_size)
    n = (frames // c.tubelet_size) * (c.crop_size // c.patch_size) ** 2
    per_frame = (c.crop_size // c.patch_size) ** 2
    cut = (n // per_frame) * 3 // 4 * per_frame  # first three quarters of the clip are context, the rest is predicted
    cases = {"future_quarter": (torch.arange(cut), torch.arange(cut, n))}
    if not a.skip_full:
        cases["all_to_all"] = (torch.arange(n), torch.arange(n))
    res = {"ckpt": a.ckpt, "frames": frames, "tokens": n, "input": a.video or "noise"}
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    try:
        sd = ref.state_dict()
        t0 = time.time(); enc = TtVJEPA2Encoder(dev, sd, c); pred = TtVJEPA2Predictor(dev, sd, c); res["load_s"] = round(time.time() - t0, 1)
        with torch.no_grad():
            t0 = time.time(); rfeat = ref(pixel_values_videos=vid, skip_predictor=True).last_hidden_state; res["cpu_encoder_s"] = round(time.time() - t0, 2)
        times = []
        for _ in range(a.reps):
            t0 = time.time(); feat = ttnn.to_torch(enc(vid)).float(); times.append(round(time.time() - t0, 3))
        res["tt_encoder_s"] = times; res["encoder_pcc"] = round(pcc(feat, rfeat), 5)
        print(json.dumps(res)); sys.stdout.flush()
        res["predictor"] = {}
        for name, (ctx, tgt) in cases.items():
            with torch.no_grad():
                t0 = time.time(); r = ref.predictor(encoder_hidden_states=rfeat, context_mask=[ctx.unsqueeze(0)], target_mask=[tgt.unsqueeze(0)]).last_hidden_state; cpu_s = time.time() - t0
            times = []
            for _ in range(a.reps):
                t0 = time.time(); p = pred(rfeat, ctx, tgt); times.append(round(time.time() - t0, 3))
            t0 = time.time(); p2 = pred(feat, ctx, tgt)
            row = dict(context=len(ctx), target=len(tgt), pcc_ref_features=round(pcc(p, r), 5), pcc_end_to_end=round(pcc(p2, r), 5),
                       pcc_vs_true_target=round(pcc(p2, rfeat[:, tgt]), 5), ref_pcc_vs_true_target=round(pcc(r, rfeat[:, tgt]), 5), tt_s=times, cpu_s=round(cpu_s, 2))
            res["predictor"][name] = row; print(name, json.dumps(row)); sys.stdout.flush()
    finally:
        ttnn.close_mesh_device(dev)
    if a.out: json.dump(res, open(a.out, "w"), indent=1)
    print("CHECK_DONE")
