#!/usr/bin/env python
"""Benchmark ReDimNet2 speaker embeddings on data/embed (160 clean utterances, 12,720 trials).

Writes outputs/embeddings.npz (key = utterance id) and results/results.json + results.md.
RTF here = embedding extraction time per second of audio (median of 3 passes over all 160 utterances).
"""
import json
from pathlib import Path

import numpy as np

from tsebench_common import audio, bench, results
from tsebench_common.device import env_info, resolve_device
from tsebench_common.paths import repo_root, setup_caches
from tsebench_common.testset import TestSet
from tsebench_common.timing import Timer

p = bench.base_parser(__doc__)
p.add_argument("--model", default="b6", choices=[f"b{i}" for i in range(7)])
p.add_argument("--no-quality", action="store_true", help="timing only (e.g. slow CPU runs)")
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
import redimnet2_lib as rl  # noqa: E402

threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
rl.load(a.model, "cpu")  # download outside the timed load


class Utt:
    def __init__(self, uid, sub="embed"):
        self.id = uid
        self.path = ts.root / sub / f"{uid}.wav"
        self.wav, _ = audio.load(self.path, rl.SR)
        self.duration = len(self.wav) / rl.SR


utts = [Utt(l.split()[0]) for l in (ts.root / ts.meta["embed_utts"]).read_text().split("\n") if l.strip()]
utts = utts[: a.limit] if a.limit else utts
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)

mon = bench.MemoryMonitor(dev).start()
with Timer() as tl:
    model = rl.load(a.model, dev)
load_s = tl.elapsed
embs = {}


def process(u):
    embs[u.id] = rl.embed(model, u.wav, dev)


timing = bench.run(process, [] if a.no_quality else utts, utts, repeats=a.repeats)
hard_list = ts.root / "embed_hard" / "utts.txt"
if hard_list.exists() and not a.no_quality:
    for l in hard_list.read_text().split("\n"):
        if l.strip():
            u = Utt(l.split()[0], "embed_hard")
            embs[u.id] = rl.embed(model, u.wav, dev)
timing["load_time_s"] = round(load_s, 3)
timing["algorithmic_latency_ms"] = None
timing["algorithmic_latency_note"] = "segment length, 3-8 s here"
timing["note"] = "RTF = extraction time per second of audio over 160 utterances of 3-8 s (one call per utterance)"
mem = mon.stop()
if not a.no_quality:
    np.savez(outs / "embeddings.npz", **embs)

ckpt = Path(repo_root() / "cache" / "torch" / "hub" / "checkpoints")
files = [f for f in ckpt.glob(f"{a.model}-vox2-lm*")] if ckpt.exists() else []
r = results.new_results("redimnet2", f"ReDimNet2-{a.model.upper()}", "embedding")
r["model"].update(variants_tested=[f"ReDimNet2-{a.model.upper()} vox2 lm (torch.hub {rl.HUB.split(':')[1][:7]})"],
                  params=bench.count_params(model), params_source="measured",
                  disk_size_mb=bench.disk_size_mb(files) if files else None,
                  license="MIT", commercial="yes")
r["env"] = env_info(dev, "fp32", threads, ["torch", "torchaudio", "numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(utts), "timing_items": len(utts)}
r["timing"] = timing
r["memory"] = mem
r["notes"] = [f"Embedding dim {next(iter(embs.values())).shape[0]}. Cosine scoring, no score normalization."]
if a.no_quality:
    r["not_measured"] = {"quality": "timing-only run (--no-quality); quality is in the GPU run"}
results.write_all(r, a.out)
print(json.dumps({k: r["timing"][k] for k in ["rtf", "rtfx", "load_time_s"]}), json.dumps(mem), r["model"]["params"])
