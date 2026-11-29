# Results: TitaNet-Large (NeMo)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (160 items, manifest 0e02e295d6076576)
- Variants tested: nvidia/speakerverification_en_titanet_large via nemo_toolkit 3.0.0
- Params: 25325040 (measured)  Disk: 203.24 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 1.437 |
| Mode | offline |
| Audio (s, timing subset) | 799.58 |
| Processing (s, median of 3) | 2.434 |
| RTF | 0.003 |
| RTFx | 328.56 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | 506 |
| Peak RAM (MB) | 2061.3 |

## Quality

| Metric | Value |
|---|---|
| eer | 0.005 |
| min_dcf_p001 | 0.029 |
| n_trials | 12720 |
| n_target_trials | 240 |
| trial_set | data/embed/trials.txt (LibriSpeech test-clean, clean vs clean) |
| hard.eer | 0.023 |
| hard.min_dcf_p001 | 0.143 |
| hard.n_trials | 792 |
| hard.n_target_trials | 49 |
| hard.trial_set | data/embed_hard/trials.txt (clean enrollment vs noisy mixture crops) |

## Notes

- Embedding dim 192. Cosine scoring, no score normalization.
