# Results: SpeechBrain ECAPA-TDNN

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32, CPU threads 1
- Test set: tsebench-v1 (40 items, manifest 0e02e295d6076576)
- Variants tested: speechbrain/spkrec-ecapa-voxceleb (speechbrain 1.1.1)
- Params: 20767552 (measured)  Disk: 83.32 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.487 |
| Mode | offline |
| Audio (s, timing subset) | 211.96 |
| Processing (s, median of 3) | 24.839 |
| RTF | 0.117 |
| RTFx | 8.53 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 791.8 |

## Not measured

- quality: timing-only run (--no-quality); quality is in the GPU run

## Notes

- Embedding dim 192. Cosine scoring, no score normalization.
- This model is also the fixed 'pick' embedding of scripts/score.py for separate+pick rows.
