# Results: WeSpeaker SimAM-ResNet34 (VoxBlink2+VoxCeleb2)

- Status: done
- Device: cuda (Tesla T4), precision fp32 (ONNX Runtime), CPU threads 1
- Test set: tsebench-v1 (160 items, manifest 0e02e295d6076576)
- Variants tested: voxblink2_samresnet34_ft.onnx (WeSpeaker, ModelScope mirror)
- Params: 25205762 (measured)  Disk: 100.87 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.613 |
| Mode | offline |
| Audio (s, timing subset) | 799.58 |
| Processing (s, median of 3) | 15.617 |
| RTF | 0.02 |
| RTFx | 51.2 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | 636 |
| Peak RAM (MB) | 1023.7 |

## Quality

| Metric | Value |
|---|---|
| eer | 0.00012 |
| min_dcf_p001 | 0.004 |
| n_trials | 12720 |
| n_target_trials | 240 |
| trial_set | data/embed/trials.txt (LibriSpeech test-clean, clean vs clean) |
| hard.eer | 0.061 |
| hard.min_dcf_p001 | 0.286 |
| hard.n_trials | 792 |
| hard.n_target_trials | 49 |
| hard.trial_set | data/embed_hard/trials.txt (clean enrollment vs noisy mixture crops) |

## Notes

- Embedding dim 256. Cosine scoring, no score normalization.
