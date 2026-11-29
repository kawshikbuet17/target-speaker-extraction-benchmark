# Results: 3D-Speaker ERes2NetV2 (200k speakers, zh-cn common)

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32, CPU threads 1
- Test set: tsebench-v1 (40 items, manifest 0e02e295d6076576)
- Variants tested: iic/speech_eres2netv2_sv_zh-cn_16k-common v1.0.1 (pretrained_eres2netv2.ckpt)
- Params: 17859632 (measured)  Disk: 71.77 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.471 |
| Mode | offline |
| Audio (s, timing subset) | 211.96 |
| Processing (s, median of 3) | 38.527 |
| RTF | 0.182 |
| RTFx | 5.5 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 1711.5 |

## Not measured

- quality: timing-only run (--no-quality); quality is in the GPU run

## Notes

- Embedding dim 192. Cosine scoring, no score normalization.
