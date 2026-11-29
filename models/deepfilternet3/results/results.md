# Results: DeepFilterNet3

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: DeepFilterNet3 (deepfilternet 0.5.6 Python, default pretrained)
- Params: 2135484 (measured)  Disk: 8.72 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 2.093 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 1.621 |
| RTF | 0.008 |
| RTFx | 120.77 |
| Algorithmic latency | 40 ms (card) |
| Peak GPU mem (MB) | 1628 |
| Peak RAM (MB) | 2746.6 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 2.384 |
| si_sdri_db | -1.543 |
| si_sdri_db_by_sir.0 | -1.706 |
| si_sdri_db_by_sir.5 | -1.133 |
| si_sdri_db_by_sir.10 | -1.791 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_processed | 0.616 |
| wer_real_raw | 0.265 |
| wer_real_processed | 0.258 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_processed_median_item | 0.423 |
| wer_real_raw_median_item | 0.171 |
| wer_real_processed_median_item | 0.105 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_processed | 22.427 |

## Not measured

- chunk_compute_ms: Python API processes whole files; the streaming path is the Rust/LADSPA build (not tested)

## Notes

- Noise suppression only: it is not told who the target is, so it keeps interfering voices. Comparison baseline.
- Algorithmic latency 40 ms is from the DeepFilterNet3 paper (card), not measured.
- RTF includes 16->48->16 kHz resampling.
