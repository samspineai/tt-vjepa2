"""The README table must say what the files in results/ say."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text()


def load(name):
    return json.loads((ROOT / "results" / name).read_text())


def warm(times):
    return sum(times[1:]) / len(times[1:])


def clips(name):
    return [c for c in load(name)["cases"] if c["name"] != "noise"]


def test_classifier_default_row():
    c = clips("classifier_default.json")
    assert len(c) == 12 and all(x["top1_same"] for x in c)
    assert "same top-1 label on 12 of 12 clips, feature PCC 0.993 to 0.996" in README
    pccs = [x["feat_pcc"] for x in c]
    assert round(min(pccs), 3) == 0.993 and round(max(pccs), 3) == 0.996
    assert all(round(warm(x["tt_s"]), 2) == 0.09 for x in c) and "| 0.09 s per clip | 2.4 s |" in README
    assert min(x["cpu_s"] for x in c) == 2.39 and max(x["cpu_s"] for x in c) == 2.53
    assert "2.39 to 2.53 s" in README


def test_classifier_all_bfloat16_row():
    c = clips("classifier_all_bfloat16.json")
    assert len(c) == 12 and all(x["top1_same"] for x in c)
    pccs = [x["feat_pcc"] for x in c]
    assert round(min(pccs), 2) == 0.95 and round(max(pccs), 2) == 0.98
    assert all(round(warm(x["tt_s"]), 3) in (0.069, 0.07) for x in c)
    assert "| Same, all bfloat16 | 0.069 s | 2.4 s | same top-1 label on 12 of 12 clips, feature PCC 0.95 to 0.98 |" in README


def test_64_frame_rows():
    d = load("encoder_predictor_64_frames.json")
    assert d["frames"] == 64 and d["tokens"] == 8192
    assert round(warm(d["tt_encoder_s"]), 2) == 0.55 and round(d["cpu_encoder_s"], 1) == 17.6
    assert round(d["encoder_pcc"], 3) == 0.994
    assert "| 0.55 s | 17.6 s | feature PCC 0.994 |" in README
    p = d["predictor"]["future_quarter"]
    assert round(warm(p["tt_s"]), 2) == 0.16 and round(p["cpu_s"], 1) == 2.4 and round(p["pcc_end_to_end"], 4) == 0.9997
    assert "| 0.16 s | 2.4 s | PCC 0.9997 |" in README


def test_bfloat16_drift():
    d = load("bfloat16_drift_one_clip.json")
    assert round(d["pytorch_cpu_bfloat16_vs_fp32_feature_pcc"], 3) == 0.971
    assert "feature PCC 0.971 in" in README
