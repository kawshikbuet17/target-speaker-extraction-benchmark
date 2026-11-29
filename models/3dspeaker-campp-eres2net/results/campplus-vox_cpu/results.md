# Results: 3D-Speaker CAM++ (VoxCeleb)

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32, CPU threads 1
- Test set: tsebench-v1 (40 items, manifest 0e02e295d6076576)
- Variants tested: iic/speech_campplus_sv_en_voxceleb_16k v1.0.2 (campplus_voxceleb.bin)
- Params: 7176224 (measured)  Disk: 29.36 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.924 |
| Mode | offline |
| Audio (s, timing subset) | 211.96 |
| Processing (s, median of 3) | 8.088 |
| RTF | 0.038 |
| RTFx | 26.21 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 684.8 |

## Not measured

- quality: timing-only run (--no-quality); quality is in the GPU run

## Notes

- Embedding dim 512. Cosine scoring, no score normalization.
