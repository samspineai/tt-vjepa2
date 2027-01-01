# Guide for coding agents (and people in a hurry)

## What this repository is

V-JEPA 2 (Meta's video encoder) ported to TTNN for one Tenstorrent Blackhole chip. The code under
`models/experimental/vjepa2/` is laid out to be copied into a built tt-metal tree. `README.md` has the measured speed
and accuracy.

## First command

```bash
pip install pytest && python -m pytest tests -q
```

Expected: every test passes in a few seconds, on any machine, with no Tenstorrent hardware. These tests prove that
every file parses, every link in the docs resolves and no machine-specific path slipped in. They do **not**
prove the code is right on a chip. Run `tests` exactly as written: a bare `pytest` also collects files that need a
chip.

## What needs what

| What | Needs | Notes |
|---|---|---|
| `tests/` | CPU only | Safe to run any time |
| `models/experimental/vjepa2/demo/demo.py` | One Blackhole chip, a built tt-metal tree, a checkpoint from Hugging Face | Prints the top action classes for a clip |
| `models/experimental/vjepa2/tests/test_vjepa2.py` | The same | Compares the chip with the Hugging Face reference |

The checkpoints are not in this repository. Downloading them is the user's call: ask first.

## Rules

- Copy the model folder into the tt-metal tree as the README shows; do not edit files inside tt-metal.
- Run one chip job at a time. A second process that opens the same chip fails or hangs.
- Do not reset or flash a card unasked. If a run hangs, stop the process and report it.
- Tested on tt-metal commit `88318876`. On another commit, run the chip test first.
- The README numbers come from `results/`, written by the scripts in `models/experimental/vjepa2/perf/`.
  `tests/test_readme_numbers.py` checks the README against those files. Never edit a result file by hand. The chip
  test itself runs one synthetic clip at 16 frames.

## Changing things

- The chip code cannot be tested without a chip. If you change it, rerun `models/experimental/vjepa2/tests/test_vjepa2.py` on a chip before quoting any number.
- Numbers in the README are measurements. Do not edit one without a new measurement, and say what it was measured on.
- Keep machine-specific paths, host names and addresses out of every file; `tests/test_repo.py` checks for them.
- Never commit model weights or run outputs.
- Formatting: black, line length 120.
