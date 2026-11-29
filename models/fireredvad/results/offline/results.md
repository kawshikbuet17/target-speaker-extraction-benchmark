# Results: FireRedVAD (VAD)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: fireredvad 0.0.2, VAD (HF FireRedTeam/FireRedVAD)
- Params: 588417 (measured)  Disk: 2.37 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.689 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 0.666 |
| RTF | 0.003 |
| RTFx | 294.06 |
| Algorithmic latency | 1.625 s (1.6 s model lookahead + 25 ms window) |
| Peak GPU mem (MB) | 284 |
| Peak RAM (MB) | 666.4 |

## Quality

| Metric | Value |
|---|---|
| speech_frames_synthetic.precision | 0.992 |
| speech_frames_synthetic.recall | 0.985 |
| speech_frames_synthetic.f1 | 0.988 |
| speech_frames_real.precision | 0.991 |
| speech_frames_real.recall | 0.783 |
| speech_frames_real.f1 | 0.875 |

## Not measured

- chunk_compute_ms: offline model, whole file per call

## Notes

- Thresholds from the official README examples (speech_threshold 0.4, smooth window 5 frames).
- Stream mode: one detect_frame() call per 10 ms hop on the latest 25 ms window; the model has N2=0 (no lookahead). Algorithmic latency = 25 ms window (10 ms hop + 15 ms extra window). The 5-frame causal smoothing adds decision delay on top.
- Offline mode: N2=20 lookahead per DFSMN layer (8 layers), so it is not real-time.
