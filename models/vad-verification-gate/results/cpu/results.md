# Results: VAD + verification gate (Silero + CAM++)

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32, CPU threads 1
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: Silero VAD 6.3 (16 kHz) + 3D-Speaker CAM++ VoxCeleb (v1.0.2), 1 s blocks
- Params: 7419809 (measured)  Disk: 29.36 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.686 |
| Mode | streaming |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 17.242 |
| RTF | 0.088 |
| RTFx | 11.36 |
| Chunk (ms) | 1000 |
| Lookahead (ms) | 32 |
| Algorithmic latency (ms) | 1032 |
| Chunk compute mean/p50/p95/max (ms) | 93.837 / 91.626 / 123.72 / 178.37 |
| First-output latency (ms) | 1118.33 |
| Real-time OK (p95 < chunk) | True |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 886.2 |

## Notes

- Params: Silero 16 kHz 243,585 + CAM++ 7,176,224.
- Threshold 0.515: EER point of CAM++ on the clean LibriSpeech trials (calibrated before scoring).
- Chunk = 1 s verification block; its compute = CAM++ on the block + Silero on that block's 31 VAD chunks. Algorithmic latency = 1 s block + 32 ms VAD chunk.
- Silero sets torch to 1 CPU thread on import.
