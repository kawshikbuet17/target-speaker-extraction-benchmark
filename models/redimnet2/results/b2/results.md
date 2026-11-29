# Results: ReDimNet2-B2

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (160 items, manifest 0e02e295d6076576)
- Variants tested: ReDimNet2-B2 vox2 lm (torch.hub c5bbe0b)
- Params: 3677760 (measured)  Disk: 15.9 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.628 |
| Mode | offline |
| Audio (s, timing subset) | 799.58 |
| Processing (s, median of 3) | 6.684 |
| RTF | 0.008 |
| RTFx | 119.63 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | 470 |
| Peak RAM (MB) | 1079.7 |

## Quality

| Metric | Value |
|---|---|
| eer | 0.004 |
| min_dcf_p001 | 0.008 |
| n_trials | 12720 |
| n_target_trials | 240 |
| trial_set | data/embed/trials.txt (LibriSpeech test-clean, clean vs clean) |
| hard.eer | 0.122 |
| hard.min_dcf_p001 | 0.337 |
| hard.n_trials | 792 |
| hard.n_target_trials | 49 |
| hard.trial_set | data/embed_hard/trials.txt (clean enrollment vs noisy mixture crops) |

## Notes

- Embedding dim 192. Cosine scoring, no score normalization.
