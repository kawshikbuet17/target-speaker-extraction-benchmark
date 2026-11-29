# Results: WeSpeaker SimAM-ResNet100 (VoxBlink2+VoxCeleb2)

- Status: done
- Device: cuda (Tesla T4), precision fp32 (ONNX Runtime), CPU threads 1
- Test set: tsebench-v1 (160 items, manifest 0e02e295d6076576)
- Variants tested: voxblink2_samresnet100_ft.onnx (WeSpeaker, ModelScope mirror)
- Params: 50212224 (measured)  Disk: 201.12 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 1.55 |
| Mode | offline |
| Audio (s, timing subset) | 799.58 |
| Processing (s, median of 3) | 63.661 |
| RTF | 0.08 |
| RTFx | 12.56 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | 636 |
| Peak RAM (MB) | 1089 |

## Quality

| Metric | Value |
|---|---|
| eer | 4e-05 |
| min_dcf_p001 | 0.004 |
| n_trials | 12720 |
| n_target_trials | 240 |
| trial_set | data/embed/trials.txt (LibriSpeech test-clean, clean vs clean) |
| hard.eer | 0.102 |
| hard.min_dcf_p001 | 0.347 |
| hard.n_trials | 792 |
| hard.n_target_trials | 49 |
| hard.trial_set | data/embed_hard/trials.txt (clean enrollment vs noisy mixture crops) |

## Notes

- Embedding dim 256. Cosine scoring, no score normalization.
