#!/usr/bin/env python
"""Target-speaker ASR with multitalker-parakeet-streaming-0.6b-v1 + Sortformer v2.1: stream the enrollment, then the
mixture; print the transcript of the speaker who talked during the enrollment."""
import argparse
import json

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
from tsebench_common.paths import setup_caches

setup_caches()
import mtp_lib as M  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--enroll", required=True)
ap.add_argument("--output", required=True, help="JSON with target, transcript and all speaker-tagged words")
add_device_arg(ap)
a = ap.parse_args()
m = M.MTP(resolve_device(a.device))
text, words, target, times, _ = m.run(audio.load(a.input, M.SR)[0], audio.load(a.enroll, M.SR)[0])
json.dump({"target": target, "transcript": text, "words": words}, open(a.output, "w"))
print(f"target {target}: {text}")
