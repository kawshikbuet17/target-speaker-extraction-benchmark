# Results: SpeechBrain ECAPA-TDNN

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (160 items, manifest 0e02e295d6076576)
- Variants tested: speechbrain/spkrec-ecapa-voxceleb (speechbrain 1.1.1)
- Params: 20767552 (measured)  Disk: 83.32 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.819 |
| Mode | offline |
| Audio (s, timing subset) | 799.58 |
| Processing (s, median of 3) | 2.915 |
| RTF | 0.004 |
| RTFx | 274.32 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | 436 |
| Peak RAM (MB) | 1188 |

## Quality

| Metric | Value |
|---|---|
| eer | 0.004 |
| min_dcf_p001 | 0.033 |
| n_trials | 12720 |
| n_target_trials | 240 |
| trial_set | data/embed/trials.txt (LibriSpeech test-clean, clean vs clean) |
| hard.eer | 0.121 |
| hard.min_dcf_p001 | 0.378 |
| hard.n_trials | 792 |
| hard.n_target_trials | 49 |
| hard.trial_set | data/embed_hard/trials.txt (clean enrollment vs noisy mixture crops) |

## Notes

- Embedding dim 192. Cosine scoring, no score normalization.
- This model is also the fixed 'pick' embedding of scripts/score.py for separate+pick rows.
