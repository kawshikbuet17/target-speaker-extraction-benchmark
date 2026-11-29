# Results: FireRedVAD (Stream-VAD)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: fireredvad 0.0.2, Stream-VAD (HF FireRedTeam/FireRedVAD)
- Params: 567937 (measured)  Disk: 2.28 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.66 |
| Mode | streaming |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 104.068 |
| RTF | 0.531 |
| RTFx | 1.88 |
| Chunk (ms) | 10 |
| Lookahead (ms) | 15 |
| Algorithmic latency (ms) | 25 |
| Chunk compute mean/p50/p95/max (ms) | 5.39 / 5.126 / 7.355 / 12.682 |
| First-output latency (ms) | 29.95 |
| Real-time OK (p95 < chunk) | True |
| Peak GPU mem (MB) | 152 |
| Peak RAM (MB) | 644.2 |

## Quality

| Metric | Value |
|---|---|
| speech_frames_synthetic.precision | 0.992 |
| speech_frames_synthetic.recall | 0.983 |
| speech_frames_synthetic.f1 | 0.988 |
| speech_frames_real.precision | 0.99 |
| speech_frames_real.recall | 0.781 |
| speech_frames_real.f1 | 0.873 |

## Notes

- Thresholds from the official README examples (speech_threshold 0.4, smooth window 5 frames).
- Stream mode: one detect_frame() call per 10 ms hop on the latest 25 ms window; the model has N2=0 (no lookahead). Algorithmic latency = 25 ms window (10 ms hop + 15 ms extra window). The 5-frame causal smoothing adds decision delay on top.
- Offline mode: N2=20 lookahead per DFSMN layer (8 layers), so it is not real-time.
