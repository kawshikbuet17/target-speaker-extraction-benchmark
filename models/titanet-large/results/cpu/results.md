# Results: TitaNet-Large (NeMo)

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32, CPU threads 1
- Test set: tsebench-v1 (40 items, manifest 0e02e295d6076576)
- Variants tested: nvidia/speakerverification_en_titanet_large via nemo_toolkit 3.0.0
- Params: 25325040 (measured)  Disk: 203.24 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 1.334 |
| Mode | offline |
| Audio (s, timing subset) | 211.96 |
| Processing (s, median of 3) | 15.492 |
| RTF | 0.073 |
| RTFx | 13.68 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 1774 |

## Not measured

- quality: timing-only run (--no-quality); quality is in the GPU run

## Notes

- Embedding dim 192. Cosine scoring, no score normalization.
