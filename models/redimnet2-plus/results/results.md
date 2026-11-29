# Results: ReDimNet2+ (B6, robust)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (160 items, manifest 0e02e295d6076576)
- Variants tested: lab260/redimnet2-plus (LMFT) via lab260ru/redimnet2-plus asv code @2a8d6db
- Params: 12394784 (measured)  Disk: 100.53 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 1.283 |
| Mode | offline |
| Audio (s, timing subset) | 799.58 |
| Processing (s, median of 3) | 10.284 |
| RTF | 0.013 |
| RTFx | 77.75 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | 1762 |
| Peak RAM (MB) | 1196.9 |

## Quality

| Metric | Value |
|---|---|
| eer | 0 |
| min_dcf_p001 | 0 |
| n_trials | 12720 |
| n_target_trials | 240 |
| trial_set | data/embed/trials.txt (LibriSpeech test-clean, clean vs clean) |
| hard.eer | 0.061 |
| hard.min_dcf_p001 | 0.143 |
| hard.n_trials | 792 |
| hard.n_target_trials | 49 |
| hard.trial_set | data/embed_hard/trials.txt (clean enrollment vs noisy mixture crops) |

## Notes

- Embedding dim 192. Cosine scoring, no score normalization.
- Checkpoint loads only with return_2d_output=True (HF config says False); uses the model's own 72-mel frontend (the README's 64-mel torchaudio frontend does not fit the network).
