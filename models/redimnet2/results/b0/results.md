# Results: ReDimNet2-B0

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (160 items, manifest 0e02e295d6076576)
- Variants tested: ReDimNet2-B0 vox2 lm (torch.hub c5bbe0b)
- Params: 1115220 (measured)  Disk: 5.61 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.631 |
| Mode | offline |
| Audio (s, timing subset) | 799.58 |
| Processing (s, median of 3) | 6.619 |
| RTF | 0.008 |
| RTFx | 120.8 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | 264 |
| Peak RAM (MB) | 1066.7 |

## Quality

| Metric | Value |
|---|---|
| eer | 0.003 |
| min_dcf_p001 | 0.012 |
| n_trials | 12720 |
| n_target_trials | 240 |
| trial_set | data/embed/trials.txt (LibriSpeech test-clean, clean vs clean) |
| hard.eer | 0.061 |
| hard.min_dcf_p001 | 0.408 |
| hard.n_trials | 792 |
| hard.n_target_trials | 49 |
| hard.trial_set | data/embed_hard/trials.txt (clean enrollment vs noisy mixture crops) |

## Notes

- Embedding dim 192. Cosine scoring, no score normalization.
