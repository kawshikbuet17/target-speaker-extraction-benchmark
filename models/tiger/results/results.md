# Results: TIGER (speech)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: JusperLee/TIGER-speech (2 speakers, 16 kHz)
- Params: 821932 (measured)  Disk: 3.37 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 1.145 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 33.097 |
| RTF | 0.169 |
| RTFx | 5.92 |
| Algorithmic latency | 10 s (separation window) |
| Peak GPU mem (MB) | 1364 |
| Peak RAM (MB) | 1179.8 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 12.151 |
| si_sdri_db | 8.224 |
| si_sdri_db_by_sir.0 | 5.493 |
| si_sdri_db_by_sir.5 | 10.154 |
| si_sdri_db_by_sir.10 | 9.025 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_processed | 0.177 |
| wer_real_raw | 0.265 |
| wer_real_processed | 0.15 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_processed_median_item | 0.033 |
| wer_real_raw_median_item | 0.171 |
| wer_real_processed_median_item | 0.059 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_processed | 14.951 |
| pick_agrees_with_oracle | 0.958 |
| pick_embedding | speechbrain/spkrec-ecapa-voxceleb (cosine) |

## Notes

- Chunked separation: 10 s windows, 2 s overlap; stream order aligned to the previous window by correlation on the overlap, linear crossfade. Whole-file inference ran out of memory on ~100 s files (20 s needs ~2.1 GB allocated on the GPU).
- TIGER is blind 2-speaker separation. The target stream is picked in scripts/score.py by ECAPA cosine to the enrollment.
- Mixtures with 2 interferers have 3 speakers; TIGER still outputs 2 streams.
