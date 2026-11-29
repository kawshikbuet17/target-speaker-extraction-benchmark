# Results: Silero VAD v6

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32, CPU threads 1
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: silero-vad 6.3 JIT, 16 kHz branch
- Params: 243585 (measured)  Disk: 2.24 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.102 |
| Mode | streaming |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 3.816 |
| RTF | 0.019 |
| RTFx | 51.31 |
| Chunk (ms) | 32 |
| Lookahead (ms) | 0 |
| Algorithmic latency (ms) | 32 |
| Chunk compute mean/p50/p95/max (ms) | 0.632 / 0.617 / 1.093 / 2.546 |
| First-output latency (ms) | 32.68 |
| Real-time OK (p95 < chunk) | True |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 412.6 |

## Notes

- Params counted on the 16 kHz sub-model (_model). The JIT file also holds an 8 kHz sub-model (219009 params) that is not used here.
- Segments: hysteresis 0.5 / 0.35, min speech 250 ms, min silence 100 ms, pad 30 ms (silero defaults).
- Per-chunk time includes the host<->device copy of one 32 ms chunk.
