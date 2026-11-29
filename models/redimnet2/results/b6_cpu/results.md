# Results: ReDimNet2-B6

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32, CPU threads 1
- Test set: tsebench-v1 (40 items, manifest 0e02e295d6076576)
- Variants tested: ReDimNet2-B6 vox2 lm (torch.hub c5bbe0b)
- Params: 12394784 (measured)  Disk: 50.88 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.469 |
| Mode | offline |
| Audio (s, timing subset) | 211.96 |
| Processing (s, median of 3) | 93.638 |
| RTF | 0.442 |
| RTFx | 2.26 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 1667.6 |

## Not measured

- quality: timing-only run (--no-quality); quality is in the GPU run

## Notes

- Embedding dim 192. Cosine scoring, no score normalization.
