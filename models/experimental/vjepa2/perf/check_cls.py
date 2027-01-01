# SPDX-FileCopyrightText: © 2026 tt-vjepa2 contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Compare the TTNN V-JEPA 2 classifier with the transformers reference, layer by layer. One chip."""
import argparse, json, sys, time
import torch, ttnn
from transformers import VJEPA2ForVideoClassification
from models.experimental.vjepa2.tt import TtVJEPA2Classifier

def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()

def load_video(path, frames, size, mean, std):
    import av
    c = av.open(path); fr = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]; c.close()
    idx = torch.linspace(0, len(fr) - 1, frames).round().long().tolist()
    v = torch.stack([torch.from_numpy(fr[i]) for i in idx]).permute(0, 3, 1, 2).float() / 255.0
    h, w = v.shape[-2:]; s = int(size * 256 / 224)
    sc = s / min(h, w)
    v = torch.nn.functional.interpolate(v, size=(round(h * sc), round(w * sc)), mode="bilinear", antialias=True)
    h, w = v.shape[-2:]; t, l = (h - size) // 2, (w - size) // 2
    v = v[:, :, t:t + size, l:l + size]
    return ((v - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)).unsqueeze(0)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--videos", nargs="*", default=[])
    ap.add_argument("--out", default=None); ap.add_argument("--weights", default="bf16"); ap.add_argument("--act", default="fp32"); ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    torch.manual_seed(0)
    ref = VJEPA2ForVideoClassification.from_pretrained(a.ckpt, torch_dtype=torch.float32).eval()
    c = ref.config
    inputs = [("noise", torch.randn(1, c.frames_per_clip, 3, c.crop_size, c.crop_size))]
    for p in a.videos:
        inputs.append((p.split("/")[-1], load_video(p, c.frames_per_clip, c.crop_size, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])))
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    res = {"ckpt": a.ckpt, "weights": a.weights, "act": a.act, "cases": []}
    try:
        wd = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b}[a.weights]
        t0 = time.time(); tt = TtVJEPA2Classifier(dev, ref.state_dict(), c, weights_dtype=wd, dtype={"fp32": ttnn.float32, "bf16": ttnn.bfloat16}[a.act]); res["load_s"] = round(time.time() - t0, 1)
        for name, vid in inputs:
            with torch.no_grad():
                t0 = time.time(); r = ref(pixel_values_videos=vid, output_hidden_states=True); cpu_s = time.time() - t0
                rfeat = ref.vjepa2(pixel_values_videos=vid, skip_predictor=True).last_hidden_state
            if name == "noise":
                feats, taps = tt.encoder(vid, return_layers=True)
                layer_pcc = [round(pcc(t, h), 5) for t, h in zip(taps, r.hidden_states[-len(taps):])]
                ttnn.deallocate(feats)
            else:
                layer_pcc = None
            times = []
            for _ in range(a.reps):
                t0 = time.time(); logits, feat, pooled = tt(vid, return_features=True); times.append(round(time.time() - t0, 3))
            top_r = r.logits[0].topk(5).indices.tolist(); top_t = logits[0].topk(5).indices.tolist()
            case = dict(name=name, feat_pcc=round(pcc(feat, rfeat), 5), logits_pcc=round(pcc(logits, r.logits), 5), top1_same=top_r[0] == top_t[0],
                        top5_overlap=len(set(top_r) & set(top_t)), ref_top=[c.id2label[i] for i in top_r[:3]], tt_top=[c.id2label[i] for i in top_t[:3]],
                        tt_s=times, cpu_s=round(cpu_s, 2), layer_pcc=layer_pcc)
            print(json.dumps(case)); sys.stdout.flush(); res["cases"].append(case)
    finally:
        ttnn.close_mesh_device(dev)
    if a.out: json.dump(res, open(a.out, "w"), indent=1)
    print("CHECK_DONE")
