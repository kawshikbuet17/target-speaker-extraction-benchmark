#!/usr/bin/env python
"""Benchmark WeSpeaker SimAM-ResNet34 / ResNet100 (VoxBlink2 + VoxCeleb2 fine-tune, ONNX) on data/embed(_hard).
Writes outputs/embeddings.npz and results/results.json + results.md."""
from tsebench_common import bench, embed_bench
from tsebench_common.device import resolve_device

p = embed_bench.add_args(bench.base_parser(__doc__))
p.add_argument("--variant", default="r34", choices=["r34", "r100"])
a = p.parse_args()
dev = resolve_device(a.device)
import wsv_lib as w  # noqa: E402

threads = a.threads or 1
name = {"r34": "SimAM-ResNet34", "r100": "SimAM-ResNet100"}[a.variant]
embed_bench.run(a, "wespeaker-simam-resnet", f"WeSpeaker {name} (VoxBlink2+VoxCeleb2)",
                load=lambda: w.load(a.variant, dev, threads), embed=lambda s, x: w.embed(s, x),
                device=dev, threads=threads, precision="fp32 (ONNX Runtime)",
                variant=f"{w.FILES[a.variant]} (WeSpeaker, ModelScope mirror)",
                license="Apache-2.0 (WeSpeaker); trained on VoxBlink2 (check its data terms)", commercial="unclear",
                disk_paths=[w.path(a.variant)], libs=["onnxruntime-gpu", "torch", "torchaudio", "numpy"],
                params_fn=lambda s: bench.count_onnx_params(w.path(a.variant)))
