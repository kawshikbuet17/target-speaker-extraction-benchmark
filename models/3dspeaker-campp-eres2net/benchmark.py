#!/usr/bin/env python
"""Benchmark 3D-Speaker embeddings (CAM++ / ERes2Net / ERes2NetV2) on data/embed and data/embed_hard.
Writes outputs/embeddings.npz and results/results.json + results.md."""
from tsebench_common import bench, embed_bench
from tsebench_common.device import resolve_device
from tsebench_common.paths import setup_caches

p = embed_bench.add_args(bench.base_parser(__doc__))
p.add_argument("--variant", default="campplus-vox", choices=["campplus-vox", "eres2net-vox", "eres2netv2-common"])
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
import sd3_lib as s  # noqa: E402

threads = bench.set_threads(a.threads)
mid, rev, ckpt, *_ = s.VARIANTS[a.variant]
s.model_dir(a.variant)  # download outside the timed load
names = {"campplus-vox": "CAM++ (VoxCeleb)", "eres2net-vox": "ERes2Net-base (VoxCeleb)",
         "eres2netv2-common": "ERes2NetV2 (200k speakers, zh-cn common)"}
embed_bench.run(a, "3dspeaker-campp-eres2net", f"3D-Speaker {names[a.variant]}",
                load=lambda: s.load(a.variant, dev), embed=lambda m, x: s.embed(m, x, dev),
                device=dev, threads=threads, variant=f"{mid} {rev} ({ckpt})",
                license="Apache-2.0", commercial="yes", disk_paths=[s.model_dir(a.variant) / ckpt],
                libs=["torch", "torchaudio", "modelscope", "numpy"])
