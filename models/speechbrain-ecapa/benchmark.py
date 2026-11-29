#!/usr/bin/env python
"""Benchmark SpeechBrain ECAPA-TDNN (spkrec-ecapa-voxceleb) on data/embed and data/embed_hard.
Writes outputs/embeddings.npz and results/results.json + results.md."""
from tsebench_common import bench, embed_bench
from tsebench_common.device import resolve_device
from tsebench_common.paths import setup_caches

p = embed_bench.add_args(bench.base_parser(__doc__))
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
import sb_lib as w  # noqa: E402

threads = bench.set_threads(a.threads)
w.load("cpu")  # download outside the timed load
embed_bench.run(a, "speechbrain-ecapa", "SpeechBrain ECAPA-TDNN",
                load=lambda: w.load(dev), embed=lambda m, x: w.embed(m, x, dev),
                device=dev, threads=threads, variant=f"{w.REPO} (speechbrain 1.1.1)",
                license="Apache-2.0", commercial="yes", disk_paths=[w.SAVEDIR / "embedding_model.ckpt"],
                libs=["torch", "torchaudio", "speechbrain", "numpy"],
                params_fn=lambda m: sum(p.numel() for p in m.mods.embedding_model.parameters()),
                notes=["This model is also the fixed 'pick' embedding of scripts/score.py for separate+pick rows."])
