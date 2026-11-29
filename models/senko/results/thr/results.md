# Results: Senko + enrollment pick (cos >= tau)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: senko commit 1bcb090 [nvidia]: pyannote segmentation-3.0 VAD + CAM++ zh-en advanced + GPU spectral clustering (RAPIDS)
- Params: 8404357 (measured)  Disk: 33.74 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 58.391 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 2.143 |
| RTF | 0.011 |
| RTFx | 91.39 |
| Algorithmic latency | whole file (offline clustering) |
| Peak GPU mem (MB) | 988 |
| Peak RAM (MB) | 2572.7 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 4.462 |
| si_sdri_db | 0.534 |
| si_sdri_db_by_sir.0 | 0.135 |
| si_sdri_db_by_sir.5 | 0.978 |
| si_sdri_db_by_sir.10 | 0.49 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_gated | 0.45 |
| wer_real_raw | 0.265 |
| wer_real_gated | 0.127 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_gated_median_item | 0.134 |
| wer_real_raw_median_item | 0.171 |
| wer_real_gated_median_item | 0.066 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_gated | 14.951 |
| target_frames_synthetic.precision | 0.858 |
| target_frames_synthetic.recall | 0.855 |
| target_frames_synthetic.f1 | 0.856 |
| target_frames_real.precision | 0.804 |
| target_frames_real.recall | 0.919 |
| target_frames_real.f1 | 0.857 |

## Not measured

- chunk_compute_ms: offline (whole file)

## Notes

- Params = segmentation-3.0 (used as VAD) + CAM++ zh-en advanced (counted from the bundled checkpoints).
- Target pick: every speaker with cosine >= tau = 0.6169 (EER point on clean trials). Enrollment embedding = Senko centroid of the enrollment clip.
- raw_segments used (merged_segments fill gaps up to 4 s and drop short segments).
