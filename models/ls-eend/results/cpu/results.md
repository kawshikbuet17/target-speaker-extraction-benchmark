# Results: LS-EEND (DIHARD III) + enrollment prefeed

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: LS-EEND dih3.ckpt (FS-EEND repo commit adcdde1), 8 kHz, frame-wise streaming
- Params: 11183616 (measured)  Disk: 49.98 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.427 |
| Mode | streaming |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 37.277 |
| RTF | 0.19 |
| RTFx | 5.25 |
| Chunk (ms) | 100 |
| Lookahead (ms) | 970 |
| Algorithmic latency (ms) | 1070 |
| Chunk compute mean/p50/p95/max (ms) | 15.695 / 15.471 / 20.436 / 34.038 |
| First-output latency (ms) | 1220.88 |
| Real-time OK (p95 < chunk) | True |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 677.8 |

## Notes

- Algorithmic latency = 100 ms output frame + 9-frame conv delay (900 ms) + 70 ms feature splicing context.
- Enrollment prefeed: enrollment + 0.3 s silence + mixture; target = speaker channel most active over the enrollment frames; channel0_drift = 1 if that channel is not channel 0.
- Input resampled 16 -> 8 kHz (the model is trained on 8 kHz). Activity threshold 0.5.
