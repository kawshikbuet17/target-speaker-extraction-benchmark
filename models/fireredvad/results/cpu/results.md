# Results: FireRedVAD (Stream-VAD)

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32, CPU threads 1
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: fireredvad 0.0.2, Stream-VAD (HF FireRedTeam/FireRedVAD)
- Params: 567937 (measured)  Disk: 2.28 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.41 |
| Mode | streaming |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 112.606 |
| RTF | 0.575 |
| RTFx | 1.74 |
| Chunk (ms) | 10 |
| Lookahead (ms) | 15 |
| Algorithmic latency (ms) | 25 |
| Chunk compute mean/p50/p95/max (ms) | 5.729 / 5.486 / 8.897 / 14.915 |
| First-output latency (ms) | 29.1 |
| Real-time OK (p95 < chunk) | True |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 428.6 |

## Notes

- Thresholds from the official README examples (speech_threshold 0.4, smooth window 5 frames).
- Stream mode: one detect_frame() call per 10 ms hop on the latest 25 ms window; the model has N2=0 (no lookahead). Algorithmic latency = 25 ms window (10 ms hop + 15 ms extra window). The 5-frame causal smoothing adds decision delay on top.
- Offline mode: N2=20 lookahead per DFSMN layer (8 layers), so it is not real-time.
