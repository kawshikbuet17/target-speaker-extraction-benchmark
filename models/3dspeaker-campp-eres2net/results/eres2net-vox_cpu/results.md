# Results: 3D-Speaker ERes2Net-base (VoxCeleb)

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32, CPU threads 1
- Test set: tsebench-v1 (40 items, manifest 0e02e295d6076576)
- Variants tested: iic/speech_eres2net_sv_en_voxceleb_16k v1.0.2 (pretrained_eres2net.ckpt)
- Params: 6610688 (measured)  Disk: 26.73 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.369 |
| Mode | offline |
| Audio (s, timing subset) | 211.96 |
| Processing (s, median of 3) | 18.093 |
| RTF | 0.085 |
| RTFx | 11.72 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 1165.5 |

## Not measured

- quality: timing-only run (--no-quality); quality is in the GPU run

## Notes

- Embedding dim 192. Cosine scoring, no score normalization.
