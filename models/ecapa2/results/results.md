# Results: ECAPA2

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (160 items, manifest 0e02e295d6076576)
- Variants tested: Jenthe/ECAPA2 ecapa2.pt (TorchScript, fp32, JIT optimizer off)
- Params: 27107708 (measured)  Disk: 108.9 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 1.237 |
| Mode | offline |
| Audio (s, timing subset) | 799.58 |
| Processing (s, median of 3) | 237.235 |
| RTF | 0.297 |
| RTFx | 3.37 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | 2098 |
| Peak RAM (MB) | 1149.8 |

## Quality

| Metric | Value |
|---|---|
| eer | 0.00048 |
| min_dcf_p001 | 0.017 |
| n_trials | 12720 |
| n_target_trials | 240 |
| trial_set | data/embed/trials.txt (LibriSpeech test-clean, clean vs clean) |
| hard.eer | 0.102 |
| hard.min_dcf_p001 | 0.358 |
| hard.n_trials | 792 |
| hard.n_target_trials | 49 |
| hard.trial_set | data/embed_hard/trials.txt (clean enrollment vs noisy mixture crops) |

## Not measured

- cpu_rtf_1_thread: 40-utterance run stopped after 4.5 h; 5-utterance probe did not finish in 50 min

## Notes

- Embedding dim 192. Cosine scoring, no score normalization.
