# Results: VoxLock (fp32)

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32 (ONNX Runtime), CPU threads 1
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: voxlock 1.3.1, onnx/v2 fp32 (HF arbazsiddiqui/voxlock @ 2413b29)
- Params: 24506217 (measured)  Disk: 98.81 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.191 |
| Mode | streaming |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 294.974 |
| RTF | 1.506 |
| RTFx | 0.66 |
| Chunk (ms) | 40 |
| Lookahead (ms) | 24 |
| Algorithmic latency (ms) | 64 |
| Chunk compute mean/p50/p95/max (ms) | 60.105 / 59.347 / 65.242 / 113.571 |
| First-output latency (ms) | 193.04 |
| Real-time OK (p95 < chunk) | False |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 269.8 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 11.883 |
| si_sdri_db | 7.956 |
| si_sdri_db_by_sir.0 | 6.881 |
| si_sdri_db_by_sir.5 | 9.395 |
| si_sdri_db_by_sir.10 | 7.593 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_processed | 0.144 |
| wer_real_raw | 0.265 |
| wer_real_processed | 0.121 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_processed_median_item | 0.029 |
| wer_real_raw_median_item | 0.171 |
| wer_real_processed_median_item | 0.053 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_processed | 11.858 |

## Not measured

- peak_gpu_mb: CPU-only package

## Notes

- Voice sample = the test set's enrollment clip (VoxLock uses its loudest 3 s); vl.stream(sample) then push().
- Algorithmic latency = 40 ms chunk + 24 ms model delay (STFT window - hop, per the authors).
- first_output = wall time from stream start (incl. voice-sample encoding) to the first non-empty push output.
- Params = initializer elements of the enroll + chunk ONNX graphs (int8 weights counted as elements).
