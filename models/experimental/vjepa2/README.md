# V-JEPA 2 on Tenstorrent

A TTNN port of Meta's [V-JEPA 2](https://arxiv.org/abs/2506.09985) video model
([Hugging Face checkpoints](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256)):
the video encoder, the attentive-pooler classifier head and the predictor. It runs on one Blackhole chip.

## What is on the chip

| Part | Where it runs |
|---|---|
| Tubelet patch embedding (2x16x16) | host reshape + one linear on the chip (same arithmetic as the strided Conv3d) |
| Encoder (ViT-L, 24 layers, 3D rotary positions) | chip |
| Attentive pooler + classifier head | chip |
| Predictor (12 layers, mask tokens) | chip; picking and sorting context and target tokens is host index work |

Rotary positions use `ttnn.alt_complex_rotate90`; attention uses `ttnn.transformer.scaled_dot_product_attention`.
The residual stream is float32 and weights are bfloat16 by default. Attention inputs (query, key, value) are cast to
bfloat16 even in the default mode, because the attention op takes no float32. A full bfloat16 mode
(`dtype=ttnn.bfloat16`) is faster (0.069 s against 0.09 s per 16-frame clip) but drifts: this model is sensitive to
16-bit activations even in PyTorch (see below).

## Measured on one Blackhole chip (p300c, QuietBox 2), batch 1, no trace

| Model | Chip | Host CPU (PyTorch, fp32) | Match with the fp32 reference |
|---|---|---|---|
| ViT-L classifier, 16 frames at 256 px (2,048 tokens) | 0.09 s per clip | 2.4 s | same top-1 label on 12 of 12 clips, feature PCC 0.993 to 0.996, logits PCC 0.997+ |
| Same, all bfloat16 | 0.069 s | 2.4 s | same top-1 label on 12 of 12 clips, feature PCC 0.95 to 0.98 (PyTorch in bfloat16: 0.971) |
| ViT-L encoder, 64 frames (8,192 tokens) | 0.55 s | 17.6 s | feature PCC 0.994 |
| Predictor, 64 frames, last quarter predicted from the rest | 0.16 s | 2.4 s | PCC 0.9997 |

The first call builds the programs and takes a few seconds. The clips were our own test clips; this is agreement
with the reference model, not an accuracy score on a labeled dataset.

These numbers come from the files in `results/` at the top of this repository, written by the two scripts in
`models/experimental/vjepa2/perf/` (`check_cls.py` for the classifier rows, `check_model.py` for the encoder and
predictor rows). The 12 clips are our own generated video clips and are not in this repository, so rerunning the
scripts needs clips of your own. Timings are wall time: the chip figure is the warm calls after the first, and the
host figure is one call per clip (2.39 to 2.53 s across the 12 clips). The host CPU model and its thread count were
not recorded. The predictor PCC is end to end: the predictor was fed the chip's own encoder features. The shipped
test is smaller: one synthetic clip at 16 frames.

## Run

```bash
pytest models/experimental/vjepa2/tests/test_vjepa2.py
python models/experimental/vjepa2/demo/demo.py --video clip.mp4
```

Checkpoints download from Hugging Face (`facebook/vjepa2-vitl-fpc16-256-ssv2` and `facebook/vjepa2-vitl-fpc64-256`);
set `VJEPA2_CLS_CKPT` / `VJEPA2_CKPT` to use local copies. Needs `transformers` with V-JEPA 2 support and `av` for the demo.

## Not done yet

- ViT-g and the action-conditioned predictor checkpoints
- Batch sizes above 1, tracing, more than one chip
- Accuracy on a labeled dataset
