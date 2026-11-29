#!/usr/bin/env python
"""Benchmark ECAPA2 (Jenthe/ECAPA2, TorchScript) on data/embed and data/embed_hard.
Writes outputs/embeddings.npz and results/results.json + results.md."""
from tsebench_common import bench, embed_bench
from tsebench_common.device import resolve_device
from tsebench_common.paths import setup_caches

p = embed_bench.add_args(bench.base_parser(__doc__))
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
import ec2_lib as w  # noqa: E402

threads = bench.set_threads(a.threads)
w.path()  # download outside the timed load
embed_bench.run(a, "ecapa2", "ECAPA2",
                load=lambda: w.load(dev), embed=lambda m, x: w.embed(m, x, dev),
                device=dev, threads=threads, variant="Jenthe/ECAPA2 ecapa2.pt (TorchScript, fp32, JIT optimizer off)",
                license="CC-BY-NC-4.0", commercial="no", disk_paths=[w.path()])
