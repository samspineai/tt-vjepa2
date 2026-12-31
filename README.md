# tt-vjepa2

[![checks](https://github.com/samspineai/tt-vjepa2/actions/workflows/ci.yml/badge.svg)](https://github.com/samspineai/tt-vjepa2/actions/workflows/ci.yml)

Meta's [V-JEPA 2](https://arxiv.org/abs/2506.09985) video model running on **one Tenstorrent Blackhole chip** with
TTNN: the video encoder, the classifier head (attentive pooler) and the predictor.

## Numbers (one chip of a p300c in a QuietBox 2, batch 1, no tracing)

| Model | Chip | Host CPU (PyTorch, fp32) | Match with the fp32 reference |
|---|---|---|---|
| ViT-L classifier, 16 frames at 256 px | 0.09 s per clip | 2.4 s | same top-1 label on 12 of 12 clips, feature PCC 0.993 to 0.996 |
| Same, all bfloat16 | 0.069 s | 2.4 s | same top-1 label on 12 of 12 clips, feature PCC 0.95 to 0.98 |
| ViT-L encoder, 64 frames (8,192 tokens) | 0.55 s | 17.6 s | feature PCC 0.994 |
| Predictor, 64 frames, last quarter predicted from the rest | 0.16 s | 2.4 s | PCC 0.9997 |

This is agreement with the reference model on our own test clips, not an accuracy score on a labeled dataset.
One finding worth knowing: V-JEPA 2 is sensitive to 16-bit activations even in PyTorch (feature PCC 0.970 in
bfloat16 on the host), so the default keeps the residual stream in float32 with bfloat16 weights.

## Run

The code is laid out as a tt-metal experimental model. Copy it into a built tt-metal tree (tested on commit
`88318876`, 2026-12-18):

```bash
cp -r models/experimental/vjepa2 $TT_METAL_HOME/models/experimental/
cd $TT_METAL_HOME
python models/experimental/vjepa2/demo/demo.py --video clip.mp4
pytest models/experimental/vjepa2/tests/test_vjepa2.py   # chip against the Hugging Face reference
```

Checkpoints download from Hugging Face (`facebook/vjepa2-vitl-fpc16-256-ssv2`, `facebook/vjepa2-vitl-fpc64-256`).
Details are in [models/experimental/vjepa2/README.md](models/experimental/vjepa2/README.md).

## Limits

- ViT-L only; ViT-g and the action-conditioned predictor are not ported.
- One chip, batch 1, no tracing.
- Improvements are welcome.

## License

Apache-2.0. Holds no weights. Not affiliated with Tenstorrent or Meta.

## Checks without hardware

```bash
pip install pytest && python -m pytest tests -q
```

Every test should pass in a few seconds. They cover file syntax, links and stray machine paths, not behavior on a
chip. [AGENTS.md](AGENTS.md) is a short guide for coding agents: what to run first and what needs hardware.
