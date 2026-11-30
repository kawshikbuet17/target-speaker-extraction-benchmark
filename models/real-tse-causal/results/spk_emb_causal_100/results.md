# Results: REAL-TSE baseline spk_emb_causal_100 (WeSep BSRNN)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: spk_emb_causal_100 (REAL-TSE Google Drive release; code REAL-TSE/wesep-real-tse @ d9ed77d)
- Params: 25049608 (measured)  Disk: 251.86 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 11.02 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 7.178 |
| RTF | 0.037 |
| RTFx | 27.28 |
| Algorithmic latency | 32 ms (one 512-sample STFT window (causal BSRNN); not run as a stream here) |
| Peak GPU mem (MB) | 9268 |
| Peak RAM (MB) | 1690.4 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 6.657 |
| si_sdri_db | 2.73 |
| si_sdri_db_by_sir.0 | 3.227 |
| si_sdri_db_by_sir.5 | 5.209 |
| si_sdri_db_by_sir.10 | -0.248 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_processed | 0.286 |
| wer_real_raw | 0.265 |
| wer_real_processed | 0.486 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_processed_median_item | 0.091 |
| wer_real_raw_median_item | 0.171 |
| wer_real_processed_median_item | 0.192 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_processed | 17.787 |

## Not measured

- chunk_compute_ms: causal model run whole-file (no streaming loop in the repo's extractor)

## Notes

- 16 kHz BSRNN (win 512, hop 128), trained on clean LibriSpeech train-clean-100 mixtures (per config.yaml).
- Repo extractor defaults: no VAD on the enrollment, output peak-normalised to 0.9.
- Causal model run over the whole file in one call: same output as streaming, but per-chunk compute and real-time OK are not measured (VoxLock, row 31, is a streaming build on this baseline).
