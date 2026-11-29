# Results: WeSpeaker SimAM-ResNet100 (VoxBlink2+VoxCeleb2)

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32 (ONNX Runtime), CPU threads 1
- Test set: tsebench-v1 (40 items, manifest 0e02e295d6076576)
- Variants tested: voxblink2_samresnet100_ft.onnx (WeSpeaker, ModelScope mirror)
- Params: 50212224 (measured)  Disk: 201.12 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 1.236 |
| Mode | offline |
| Audio (s, timing subset) | 211.96 |
| Processing (s, median of 3) | 162.543 |
| RTF | 0.767 |
| RTFx | 1.3 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 1100.4 |

## Not measured

- quality: timing-only run (--no-quality); quality is in the GPU run

## Notes

- Embedding dim 256. Cosine scoring, no score normalization.
