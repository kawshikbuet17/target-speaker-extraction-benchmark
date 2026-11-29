# Results: 3D-Speaker ERes2NetV2 (200k speakers, zh-cn common)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (160 items, manifest 0e02e295d6076576)
- Variants tested: iic/speech_eres2netv2_sv_zh-cn_16k-common v1.0.1 (pretrained_eres2netv2.ckpt)
- Params: 17859632 (measured)  Disk: 71.77 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.943 |
| Mode | offline |
| Audio (s, timing subset) | 799.58 |
| Processing (s, median of 3) | 4.635 |
| RTF | 0.006 |
| RTFx | 172.52 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | 588 |
| Peak RAM (MB) | 1076.7 |

## Quality

| Metric | Value |
|---|---|
| eer | 0.017 |
| min_dcf_p001 | 0.144 |
| n_trials | 12720 |
| n_target_trials | 240 |
| trial_set | data/embed/trials.txt (LibriSpeech test-clean, clean vs clean) |
| hard.eer | 0.082 |
| hard.min_dcf_p001 | 0.327 |
| hard.n_trials | 792 |
| hard.n_target_trials | 49 |
| hard.trial_set | data/embed_hard/trials.txt (clean enrollment vs noisy mixture crops) |

## Notes

- Embedding dim 192. Cosine scoring, no score normalization.
