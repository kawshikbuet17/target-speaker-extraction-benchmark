# Results: 3D-Speaker CAM++ (VoxCeleb)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (160 items, manifest 0e02e295d6076576)
- Variants tested: iic/speech_campplus_sv_en_voxceleb_16k v1.0.2 (campplus_voxceleb.bin)
- Params: 7176224 (measured)  Disk: 29.36 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 1.368 |
| Mode | offline |
| Audio (s, timing subset) | 799.58 |
| Processing (s, median of 3) | 10.361 |
| RTF | 0.013 |
| RTFx | 77.17 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | 190 |
| Peak RAM (MB) | 1138.8 |

## Quality

| Metric | Value |
|---|---|
| eer | 4e-05 |
| min_dcf_p001 | 0.008 |
| n_trials | 12720 |
| n_target_trials | 240 |
| trial_set | data/embed/trials.txt (LibriSpeech test-clean, clean vs clean) |
| hard.eer | 0.061 |
| hard.min_dcf_p001 | 0.399 |
| hard.n_trials | 792 |
| hard.n_target_trials | 49 |
| hard.trial_set | data/embed_hard/trials.txt (clean enrollment vs noisy mixture crops) |

## Notes

- Embedding dim 512. Cosine scoring, no score normalization.
