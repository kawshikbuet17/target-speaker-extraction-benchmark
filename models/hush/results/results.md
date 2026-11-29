# Results: Hush

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32 (ONNX, native lib), CPU threads None
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: Hush advanced_dfnet16k (Weya NC prebuilt lib, repo commit 9f6414e)
- Params: 2281116 (measured)  Disk: 23.55 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.191 |
| Mode | streaming |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 15.162 |
| RTF | 0.077 |
| RTFx | 12.91 |
| Chunk (ms) | 10 |
| Lookahead (ms) | 10 |
| Algorithmic latency (ms) | 20 |
| Chunk compute mean/p50/p95/max (ms) | 0.773 / 0.826 / 1.477 / 3.897 |
| First-output latency (ms) | 21.17 |
| Real-time OK (p95 < chunk) | True |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 86.7 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 3.62 |
| si_sdri_db | -0.307 |
| si_sdri_db_by_sir.0 | -1.883 |
| si_sdri_db_by_sir.5 | 0.349 |
| si_sdri_db_by_sir.10 | 0.614 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_processed | 0.399 |
| wer_real_raw | 0.265 |
| wer_real_processed | 0.148 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_processed_median_item | 0.275 |
| wer_real_raw_median_item | 0.171 |
| wer_real_processed_median_item | 0.053 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_processed | 1.547 |

## Not measured

- peak_gpu_mb: CPU-only library
- cpu_threads: set inside the prebuilt library (not exposed)

## Notes

- Params summed over 3 ONNX graphs in the bundle (df_dec.onnx, enc.onnx, erb_dec.onnx).
- Algorithmic latency 20 ms = 10 ms frame + 10 ms output delay (measured by cross-correlation; card says ~20 ms).
- Disk size = ONNX bundle + libweya_nc.so (the library embeds ONNX Runtime).
