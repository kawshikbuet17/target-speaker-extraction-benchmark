# Results: MossFormer2_SS_16K

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: alibabasglab/MossFormer2_SS_16K (2 speakers, 16 kHz)
- Params: 55735410 (measured)  Disk: 670.35 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 2.832 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 93.227 |
| RTF | 0.476 |
| RTFx | 2.1 |
| Algorithmic latency | 10 s (separation window) |
| Peak GPU mem (MB) | 1656 |
| Peak RAM (MB) | 1493.6 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 14.904 |
| si_sdri_db | 10.977 |
| si_sdri_db_by_sir.0 | 11.143 |
| si_sdri_db_by_sir.5 | 13.02 |
| si_sdri_db_by_sir.10 | 8.768 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_processed | 0.174 |
| wer_real_raw | 0.265 |
| wer_real_processed | 0.208 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_processed_median_item | 0.033 |
| wer_real_raw_median_item | 0.171 |
| wer_real_processed_median_item | 0.041 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_processed | 25.778 |
| pick_agrees_with_oracle | 1 |
| pick_embedding | speechbrain/spkrec-ecapa-voxceleb (cosine) |

## Notes

- Chunked separation: 10 s windows, 2 s overlap; stream order aligned to the previous window by correlation on the overlap, linear crossfade (tsebench_common.separation.chunked). ClearerVoice's own long-file decode does not align the stream order between segments.
- Each stream is scaled to the mixture RMS, as in ClearerVoice's decode.
- Blind 2-speaker separation. The target stream is picked in scripts/score.py by ECAPA cosine to the enrollment.
- Mixtures with 2 interferers have 3 speakers; the model still outputs 2 streams.
- Extra candidate for soft mode (not a row of the xlsx).
