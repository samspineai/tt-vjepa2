# SPDX-FileCopyrightText: © 2026 tt-vjepa2 contributors
# SPDX-License-Identifier: Apache-2.0

"""V-JEPA 2 on one chip against the Hugging Face reference (fp32 on the host)."""

import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.vjepa2.common import BASE_CKPT, CLASSIFIER_CKPT, pcc, synthetic_video
from models.experimental.vjepa2.tt import TtVJEPA2Classifier, TtVJEPA2Encoder, TtVJEPA2Predictor

ONE_CHIP = pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)


@ONE_CHIP
def test_classifier(mesh_device):
    from transformers import VJEPA2ForVideoClassification

    ref = VJEPA2ForVideoClassification.from_pretrained(CLASSIFIER_CKPT, torch_dtype=torch.float32).eval()
    c = ref.config
    video = synthetic_video(c.frames_per_clip, c.crop_size)
    with torch.no_grad():
        t0 = time.time()
        r = ref(pixel_values_videos=video, output_hidden_states=True)
        cpu_s = time.time() - t0
        rfeat = ref.vjepa2(pixel_values_videos=video, skip_predictor=True).last_hidden_state
    tt = TtVJEPA2Classifier(mesh_device, ref.state_dict(), c)
    logits, feats, _ = tt(video, return_features=True)  # first call builds the programs
    t0 = time.time()
    logits, feats, _ = tt(video, return_features=True)
    tt_s = time.time() - t0
    f_pcc, l_pcc = pcc(feats, rfeat), pcc(logits, r.logits)
    logger.info(f"features pcc {f_pcc:.5f} logits pcc {l_pcc:.5f} chip {tt_s:.3f} s host {cpu_s:.2f} s")
    # Bars below the usual 0.999: attention inputs are bfloat16 (the op takes no float32) and this model is
    # sensitive to 16-bit activations. The README reports feature PCC 0.993 to 0.996 in this mode. Which of the
    # two causes the gap was not isolated.
    assert f_pcc > 0.98 and l_pcc > 0.99
    assert int(logits.argmax()) == int(r.logits.argmax())


@ONE_CHIP
def test_encoder_and_predictor(mesh_device):
    from transformers import VJEPA2Model

    ref = VJEPA2Model.from_pretrained(BASE_CKPT, torch_dtype=torch.float32).eval()
    c = ref.config
    frames = 16  # the 64-frame checkpoint also runs at 16 frames; a full 64-frame clip is 8,192 tokens
    video = synthetic_video(frames, c.crop_size)
    per_frame = (c.crop_size // c.patch_size) ** 2
    n = frames // c.tubelet_size * per_frame
    cut = n * 3 // 4  # the first three quarters are context, the last quarter is predicted
    ctx, tgt = torch.arange(cut), torch.arange(cut, n)
    with torch.no_grad():
        rfeat = ref(pixel_values_videos=video, skip_predictor=True).last_hidden_state
        rpred = ref.predictor(
            encoder_hidden_states=rfeat, context_mask=[ctx.unsqueeze(0)], target_mask=[tgt.unsqueeze(0)]
        ).last_hidden_state
    sd = ref.state_dict()
    enc, pred = TtVJEPA2Encoder(mesh_device, sd, c), TtVJEPA2Predictor(mesh_device, sd, c)
    feat = ttnn.to_torch(enc(video)).float()
    e_pcc = pcc(feat, rfeat)
    p_pcc = pcc(pred(rfeat, ctx, tgt), rpred)
    p2_pcc = pcc(pred(feat, ctx, tgt), rpred)
    logger.info(f"encoder pcc {e_pcc:.5f} predictor pcc {p_pcc:.5f} end to end {p2_pcc:.5f}")
    # The predictor alone on reference features holds the usual 0.999 bar. The encoder and the end-to-end path get
    # lower bars for the same reason as in test_classifier (bfloat16 attention inputs).
    assert e_pcc > 0.98 and p_pcc > 0.999 and p2_pcc > 0.99
