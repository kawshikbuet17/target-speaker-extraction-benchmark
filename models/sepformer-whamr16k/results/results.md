# Results: SepFormer (WHAMR! 16 kHz)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: speechbrain/sepformer-whamr16k (2 speakers, 16 kHz, trained on noisy reverberant mixtures)
- Params: 25679361 (measured)  Disk: 113.15 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.835 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 54.661 |
| RTF | 0.279 |
| RTFx | 3.58 |
| Algorithmic latency | 10 s (separation window) |
| Peak GPU mem (MB) | 1910 |
| Peak RAM (MB) | 1055.3 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 6.186 |
| si_sdri_db | 2.259 |
| si_sdri_db_by_sir.0 | 4.895 |
| si_sdri_db_by_sir.5 | 4.189 |
| si_sdri_db_by_sir.10 | -2.307 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_processed | 0.184 |
| wer_real_raw | 0.265 |
| wer_real_processed | 0.389 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_processed_median_item | 0.034 |
| wer_real_raw_median_item | 0.171 |
| wer_real_processed_median_item | 0.192 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_processed | 19.333 |
| pick_agrees_with_oracle | 0.958 |
| pick_embedding | speechbrain/spkrec-ecapa-voxceleb (cosine) |

## Notes

- Chunked separation: 10 s windows, 2 s overlap; stream order aligned to the previous window by correlation on the overlap, linear crossfade (tsebench_common.separation.chunked).
- Each stream is scaled to the mixture RMS (SepFormer output scale is arbitrary).
- Blind 2-speaker separation. The target stream is picked in scripts/score.py by ECAPA cosine to the enrollment.
- Mixtures with 2 interferers have 3 speakers; the model still outputs 2 streams.
- Extra candidate for soft mode (not a row of the xlsx).
