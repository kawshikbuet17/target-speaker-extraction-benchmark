# Results: 3D-Speaker ERes2Net-base (VoxCeleb)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (160 items, manifest 0e02e295d6076576)
- Variants tested: iic/speech_eres2net_sv_en_voxceleb_16k v1.0.2 (pretrained_eres2net.ckpt)
- Params: 6610688 (measured)  Disk: 26.73 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.761 |
| Mode | offline |
| Audio (s, timing subset) | 799.58 |
| Processing (s, median of 3) | 4.841 |
| RTF | 0.006 |
| RTFx | 165.18 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | 306 |
| Peak RAM (MB) | 1082.3 |

## Quality

| Metric | Value |
|---|---|
| eer | 0.004 |
| min_dcf_p001 | 0.013 |
| n_trials | 12720 |
| n_target_trials | 240 |
| trial_set | data/embed/trials.txt (LibriSpeech test-clean, clean vs clean) |
| hard.eer | 0.082 |
| hard.min_dcf_p001 | 0.204 |
| hard.n_trials | 792 |
| hard.n_target_trials | 49 |
| hard.trial_set | data/embed_hard/trials.txt (clean enrollment vs noisy mixture crops) |

## Notes

- Embedding dim 192. Cosine scoring, no score normalization.
