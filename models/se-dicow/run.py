#!/usr/bin/env python
"""Target-speaker ASR with SE-DiCoW on a DiariZen diarization. First run ../diarizen/run.py on the same mixture and
enrollment (it writes the diarization and each speaker's cosine to the enrollment); SE-DiCoW then transcribes the
speaker closest to the enrollment, conditioned on silence / target / non-target / overlap masks."""
import argparse
import json

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
from tsebench_common.paths import setup_caches

setup_caches()
import dicow_lib as D  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--diar", required=True, help="JSON from ../diarizen/run.py (keys: diarization, speaker_cosine)")
ap.add_argument("--output", required=True)
add_device_arg(ap)
a = ap.parse_args()
o = json.load(open(a.diar))
target = str(max(o["speaker_cosine"], key=o["speaker_cosine"].get))
pipe = D.load(resolve_device(a.device))
text, words, _ = D.run(pipe, audio.load(a.input, D.SR)[0], o["diarization"], target)
json.dump({"target": target, "transcript": text, "words": words}, open(a.output, "w"))
print(f"target speaker {target}: {text}")
