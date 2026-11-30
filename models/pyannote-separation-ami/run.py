#!/usr/bin/env python
"""Separate a mixture with pyannote speech-separation-ami-1.0 (needs HF_TOKEN) and pick the source closest to the
enrollment. Writes every source as s<k>.wav, the picked one as target.wav, and target.json (segments, cosines)."""
import argparse
import json
from pathlib import Path

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
from tsebench_common.paths import setup_caches

setup_caches()
import sep_lib as S  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--enroll", required=True)
ap.add_argument("--output-dir", required=True)
add_device_arg(ap)
a = ap.parse_args()
out = Path(a.output_dir)
out.mkdir(parents=True, exist_ok=True)
m = S.Sep(resolve_device(a.device))
x, _ = audio.load(a.input, S.SR)
src, segs, labels, sims = m.run(x, audio.load(a.enroll, S.SR)[0])
for k in range(len(src)):
    audio.save(out / f"s{k}.wav", src[k], S.SR)
best = max(sims, key=sims.get) if sims else None
if best is not None:
    audio.save(out / "target.wav", src[labels.index(best)], S.SR)
json.dump({"target": best, "segments": S.merge(segs, best) if best else [], "speaker_cosine": sims}, open(out / "target.json", "w"))
print(f"{len(src)} sources, cosine {sims}, picked {best}")
