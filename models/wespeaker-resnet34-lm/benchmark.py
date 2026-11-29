#!/usr/bin/env python
"""Benchmark WeSpeaker ResNet34-LM (pyannote) on data/embed and data/embed_hard.
Writes outputs/embeddings.npz and results/results.json + results.md."""
from tsebench_common import bench, embed_bench
from tsebench_common.device import resolve_device
from tsebench_common.paths import repo_root, setup_caches

p = embed_bench.add_args(bench.base_parser(__doc__))
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
import wsp_lib as w  # noqa: E402

threads = bench.set_threads(a.threads)
w.load("cpu")  # download outside the timed load
embed_bench.run(a, "wespeaker-resnet34-lm", "WeSpeaker ResNet34-LM (pyannote)",
                load=lambda: w.load(dev), embed=lambda m, x: w.embed(m, x, dev),
                device=dev, threads=threads, variant=f"{w.REPO} via pyannote.audio 4.1.1",
                license="CC-BY-4.0", commercial="yes",
                disk_paths=[repo_root() / "cache" / "hf" / "models--pyannote--wespeaker-voxceleb-resnet34-LM"],
                libs=["torch", "torchaudio", "pyannote.audio", "numpy"])
