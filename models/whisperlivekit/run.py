#!/usr/bin/env python
"""Target-speaker ASR with WhisperLiveKit (faster-whisper large-v3-turbo, LocalAgreement + Sortformer diarization):
play the enrollment, then the mixture, in real time; keep the words of the speaker heard during the enrollment."""
import argparse
import json

from tsebench_common import audio
from tsebench_common.device import add_device_arg
from tsebench_common.paths import setup_caches

setup_caches()
import wlk_lib as W  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--enroll", required=True)
ap.add_argument("--output", required=True, help="JSON with target, transcript and all speaker-tagged words")
ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1.0 = real time, 0 = as fast as possible)")
add_device_arg(ap)
a = ap.parse_args()
W.load()
text, words, target, met, _ = W.run(audio.load(a.input, W.SR)[0], audio.load(a.enroll, W.SR)[0], speed=a.speed)
json.dump({"target": target, "transcript": text, "words": words}, open(a.output, "w"))
print(f"target speaker {target}: {text}")
