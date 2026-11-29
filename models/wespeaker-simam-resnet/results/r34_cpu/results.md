# Results: WeSpeaker SimAM-ResNet34 (VoxBlink2+VoxCeleb2)

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32 (ONNX Runtime), CPU threads 1
- Test set: tsebench-v1 (40 items, manifest 0e02e295d6076576)
- Variants tested: voxblink2_samresnet34_ft.onnx (WeSpeaker, ModelScope mirror)
- Params: 25205762 (measured)  Disk: 100.87 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.428 |
| Mode | offline |
| Audio (s, timing subset) | 211.96 |
| Processing (s, median of 3) | 52.275 |
| RTF | 0.247 |
| RTFx | 4.05 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 925.8 |

## Not measured

- quality: timing-only run (--no-quality); quality is in the GPU run

## Notes

- Embedding dim 256. Cosine scoring, no score normalization.
