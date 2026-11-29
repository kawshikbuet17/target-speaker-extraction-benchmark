# Results: VAD + verification gate (Silero + CAM++), threshold 0.3

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 1
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: Silero VAD 6.3 (16 kHz) + 3D-Speaker CAM++ VoxCeleb (v1.0.2), 1 s blocks
- Params: 7419809 (measured)  Disk: 29.36 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 1.091 |
| Mode | streaming |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 16.526 |
| RTF | 0.084 |
| RTFx | 11.85 |
| Chunk (ms) | 1000 |
| Lookahead (ms) | 32 |
| Algorithmic latency (ms) | 1032 |
| Chunk compute mean/p50/p95/max (ms) | 90.887 / 89.383 / 108.483 / 138.887 |
| First-output latency (ms) | 1122.01 |
| Real-time OK (p95 < chunk) | True |
| Peak GPU mem (MB) | 200 |
| Peak RAM (MB) | 1266.7 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 1.192 |
| si_sdri_db | -2.735 |
| si_sdri_db_by_sir.0 | -1.634 |
| si_sdri_db_by_sir.5 | -3.17 |
| si_sdri_db_by_sir.10 | -3.4 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_gated | 0.409 |
| wer_real_raw | 0.265 |
| wer_real_gated | 0.087 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_gated_median_item | 0.422 |
| wer_real_raw_median_item | 0.171 |
| wer_real_gated_median_item | 0.064 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_gated | 1.289 |
| target_frames_synthetic.precision | 0.939 |
| target_frames_synthetic.recall | 0.602 |
| target_frames_synthetic.f1 | 0.733 |
| target_frames_real.precision | 0.958 |
| target_frames_real.recall | 0.913 |
| target_frames_real.f1 | 0.935 |

## Notes

- Params: Silero 16 kHz 243,585 + CAM++ 7,176,224.
- Threshold 0.3 picked from the sweep on this test set (optimistic; not calibrated beforehand). Timing copied from the 0.515 run (the threshold does not change compute).
- Chunk = 1 s verification block; its compute = CAM++ on the block + Silero on that block's 31 VAD chunks. Algorithmic latency = 1 s block + 32 ms VAD chunk.
- Silero sets torch to 1 CPU thread on import.
