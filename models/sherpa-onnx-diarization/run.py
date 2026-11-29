#!/usr/bin/env python
"""Target-speaker gate with sherpa-onnx offline diarization: diarize, then keep the speaker(s) closest to the enrollment.
CPU (ONNX Runtime). --tau keeps every speaker with cosine >= tau; default keeps only the best one."""
import argparse
import json
import warnings

import numpy as np

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
import sherpa_lib as s

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--enroll", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--output-wav", default=None)
ap.add_argument("--tau", type=float, default=None)
add_device_arg(ap)
a = ap.parse_args()
if resolve_device(a.device) == "cuda":
    warnings.warn("this pip build of sherpa-onnx runs on CPU; using cpu")
d = s.Diarizer()
x, _ = audio.load(a.input, s.SR)
segs, sims = d.run(x, audio.load(a.enroll, s.SR)[0])
keep = s.pick(segs, sims, a.tau)
json.dump({"segments": keep, "diarization": segs, "speaker_cosine": sims}, open(a.output, "w"))
print(f"{len(sims)} speakers, cosine {sims}, kept {sum(e - b for b, e in keep):.1f}s")
if a.output_wav:
    m = np.zeros(len(x), np.float32)
    for b, e in keep:
        m[int(b * s.SR):int(e * s.SR)] = 1
    audio.save(a.output_wav, x * m, s.SR)
