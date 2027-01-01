# Changelog

## Unreleased

- Added the raw result files behind the README table (`results/`) and the two scripts that wrote them
  (`models/experimental/vjepa2/perf/`), with a test that ties the README numbers to the files.
- README wording: timings are labeled as wall time, the bfloat16 speed is given in seconds, and the bfloat16 attention
  inputs of the default mode are stated. Test thresholds are explained at the test site. No change to the chip code or
  to any measured number.

## 0.1.1

- Checks that run without Tenstorrent hardware (`python -m pytest tests -q`) and a CI workflow that runs them.
- `AGENTS.md`: what to run first, what needs hardware, and the rules for chip runs.
- Contributing and security notes.
- No change to the code that runs on the chips or to any measured number.

## 0.1.0

- First public release.
