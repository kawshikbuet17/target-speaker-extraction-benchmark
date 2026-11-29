# Results: ReDimNet2+ (B6, robust)

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32, CPU threads 1
- Test set: tsebench-v1 (40 items, manifest 0e02e295d6076576)
- Variants tested: lab260/redimnet2-plus (LMFT) via lab260ru/redimnet2-plus asv code @2a8d6db
- Params: 12394784 (measured)  Disk: 100.53 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.718 |
| Mode | offline |
| Audio (s, timing subset) | 211.96 |
| Processing (s, median of 3) | 90.523 |
| RTF | 0.427 |
| RTFx | 2.34 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 2125.1 |

## Not measured

- quality: timing-only run (--no-quality); quality is in the GPU run

## Notes

- Embedding dim 192. Cosine scoring, no score normalization.
- Checkpoint loads only with return_2d_output=True (HF config says False); uses the model's own 72-mel frontend (the README's 64-mel torchaudio frontend does not fit the network).
