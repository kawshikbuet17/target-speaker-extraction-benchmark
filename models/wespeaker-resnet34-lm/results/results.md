# Results: WeSpeaker ResNet34-LM (pyannote)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (160 items, manifest 0e02e295d6076576)
- Variants tested: pyannote/wespeaker-voxceleb-resnet34-LM via pyannote.audio 4.1.1
- Params: 6634336 (measured)  Disk: 26.65 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.887 |
| Mode | offline |
| Audio (s, timing subset) | 799.58 |
| Processing (s, median of 3) | 1.948 |
| RTF | 0.002 |
| RTFx | 410.42 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | 232 |
| Peak RAM (MB) | 1443.4 |

## Quality

| Metric | Value |
|---|---|
| eer | 0.004 |
| min_dcf_p001 | 0.013 |
| n_trials | 12720 |
| n_target_trials | 240 |
| trial_set | data/embed/trials.txt (LibriSpeech test-clean, clean vs clean) |
| hard.eer | 0.062 |
| hard.min_dcf_p001 | 0.204 |
| hard.n_trials | 792 |
| hard.n_target_trials | 49 |
| hard.trial_set | data/embed_hard/trials.txt (clean enrollment vs noisy mixture crops) |

## Notes

- Embedding dim 256. Cosine scoring, no score normalization.
