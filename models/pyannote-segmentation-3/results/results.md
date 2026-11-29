# Results: pyannote segmentation-3.0 (as VAD)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: pyannote/segmentation-3.0 via pyannote.audio 3.3.2 VoiceActivityDetection (min_duration_on/off 0)
- Params: 1473265 (measured)  Disk: not measured MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.99 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 0.518 |
| RTF | 0.003 |
| RTFx | 378.11 |
| Algorithmic latency | 10 s (10 s segmentation window (offline, 1 s step)) |
| Peak GPU mem (MB) | 1292 |
| Peak RAM (MB) | 1168.9 |

## Quality

| Metric | Value |
|---|---|
| speech_frames_synthetic.precision | 0.989 |
| speech_frames_synthetic.recall | 0.982 |
| speech_frames_synthetic.f1 | 0.986 |
| speech_frames_real.precision | 0.992 |
| speech_frames_real.recall | 0.798 |
| speech_frames_real.f1 | 0.885 |

## Not measured

- chunk_compute_ms: offline sliding-window pipeline
- target_gating: this row scores the model as a VAD; target gating with it is covered by diart and the pyannote pipelines

## Notes

- Speech = any local speaker active (powerset output, up to 3 speakers per 10 s window).
