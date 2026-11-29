#!/usr/bin/env python
"""Benchmark ReDimNet2+ (lab260, B6 backbone) on data/embed and data/embed_hard.
Writes outputs/embeddings.npz and results/results.json + results.md."""
from tsebench_common import bench, embed_bench
from tsebench_common.device import resolve_device
from tsebench_common.paths import setup_caches

p = embed_bench.add_args(bench.base_parser(__doc__))
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
import rdp_lib as w  # noqa: E402

threads = bench.set_threads(a.threads)
w.ckpt()  # download outside the timed load
embed_bench.run(a, "redimnet2-plus", "ReDimNet2+ (B6, robust)",
                load=lambda: w.load(dev), embed=lambda m, x: w.embed(m, x, dev),
                device=dev, threads=threads, variant="lab260/redimnet2-plus (LMFT) via lab260ru/redimnet2-plus asv code @2a8d6db",
                license="Apache-2.0 (weights), MIT (code)", commercial="yes", disk_paths=[w.ckpt()],
                notes=["Checkpoint loads only with return_2d_output=True (HF config says False); uses the model's own "
                       "72-mel frontend (the README's 64-mel torchaudio frontend does not fit the network)."])
