# Results: Silero VAD v6

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 1
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: silero-vad 6.3 JIT, 16 kHz branch
- Params: 243585 (measured)  Disk: 2.24 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.435 |
| Mode | streaming |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 6.123 |
| RTF | 0.031 |
| RTFx | 31.98 |
| Chunk (ms) | 32 |
| Lookahead (ms) | 0 |
| Algorithmic latency (ms) | 32 |
| Chunk compute mean/p50/p95/max (ms) | 0.999 / 0.982 / 1.425 / 3.234 |
| First-output latency (ms) | 33.12 |
| Real-time OK (p95 < chunk) | True |
| Peak GPU mem (MB) | 152 |
| Peak RAM (MB) | 837.8 |

## Quality

| Metric | Value |
|---|---|
| speech_frames_synthetic.precision | 0.997 |
| speech_frames_synthetic.recall | 0.979 |
| speech_frames_synthetic.f1 | 0.988 |
| speech_frames_real.precision | 0.99 |
| speech_frames_real.recall | 0.775 |
| speech_frames_real.f1 | 0.869 |

## Notes

- Params counted on the 16 kHz sub-model (_model). The JIT file also holds an 8 kHz sub-model (219009 params) that is not used here.
- Segments: hysteresis 0.5 / 0.35, min speech 250 ms, min silence 100 ms, pad 30 ms (silero defaults).
- Per-chunk time includes the host<->device copy of one 32 ms chunk.
- silero_vad sets torch.set_num_threads(1) on import, so all runs use 1 CPU thread.
