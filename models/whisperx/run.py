#!/usr/bin/env python
"""Target-speaker transcript with WhisperX: transcribe (large-v3-turbo), align words, diarize (community-1),
keep the words of the speaker closest to the enrollment. Needs HF_TOKEN in the environment."""
import argparse
import json

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
from tsebench_common.paths import setup_caches

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--enroll", required=True)
ap.add_argument("--output", required=True, help="target transcript .txt (a .json with all words is written next to it)")
add_device_arg(ap)
a = ap.parse_args()
setup_caches()
dev = resolve_device(a.device)
import wx_lib as W  # noqa: E402

m = W.WX(dev)
text, words, sims, tgt = m.run(audio.load(a.input, W.SR)[0], audio.load(a.enroll, W.SR)[0])
open(a.output, "w").write(text + "\n")
json.dump({"target": tgt, "speaker_cosine": sims, "words": words}, open(a.output.rsplit(".", 1)[0] + ".json", "w"))
print(f"target {tgt} ({sims}):\n{text}")
