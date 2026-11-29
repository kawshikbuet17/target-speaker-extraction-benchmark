# Results: ReDimNet2-B0

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32, CPU threads 1
- Test set: tsebench-v1 (40 items, manifest 0e02e295d6076576)
- Variants tested: ReDimNet2-B0 vox2 lm (torch.hub c5bbe0b)
- Params: 1115220 (measured)  Disk: 5.61 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.262 |
| Mode | offline |
| Audio (s, timing subset) | 211.96 |
| Processing (s, median of 3) | 7.46 |
| RTF | 0.035 |
| RTFx | 28.41 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 868.4 |

## Not measured

- quality: timing-only run (--no-quality); quality is in the GPU run

## Notes

- Embedding dim 192. Cosine scoring, no score normalization.
