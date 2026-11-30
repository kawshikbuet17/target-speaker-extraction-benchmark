#!/usr/bin/env python
"""Extract the enrolled speaker with SoloSpeech (generative cascade, test_v2.py settings: 200 DDIM steps, 4 candidates
reranked by ECAPA, Fast-GeCo correction). Inputs longer than 10 s are processed in 10 s windows with a 1 s crossfade.
Very slow: about 29x real time on a (throttled) T4."""
import argparse

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
from tsebench_common.paths import setup_caches

setup_caches()
import solo_lib as S  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--enroll", required=True)
ap.add_argument("--output", required=True)
add_device_arg(ap)
a = ap.parse_args()
m = S.Solo(resolve_device(a.device))
audio.save(a.output, m.extract_long(audio.load(a.input, S.SR)[0], audio.load(a.enroll, S.SR)[0]), S.SR)
print("wrote", a.output)
