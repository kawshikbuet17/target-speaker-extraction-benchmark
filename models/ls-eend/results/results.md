# Results: LS-EEND (DIHARD III) + enrollment prefeed

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: LS-EEND dih3.ckpt (FS-EEND repo commit adcdde1), 8 kHz, frame-wise streaming
- Params: 11183616 (measured)  Disk: 49.98 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.973 |
| Mode | streaming |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 40.911 |
| RTF | 0.209 |
| RTFx | 4.79 |
| Chunk (ms) | 100 |
| Lookahead (ms) | 970 |
| Algorithmic latency (ms) | 1070 |
| Chunk compute mean/p50/p95/max (ms) | 17.547 / 17.469 / 23.463 / 36.3 |
| First-output latency (ms) | 1236.91 |
| Real-time OK (p95 < chunk) | True |
| Peak GPU mem (MB) | 206 |
| Peak RAM (MB) | 1062.4 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 5.143 |
| si_sdri_db | 1.216 |
| si_sdri_db_by_sir.0 | 0.794 |
| si_sdri_db_by_sir.5 | 1.62 |
| si_sdri_db_by_sir.10 | 1.233 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_gated | 0.182 |
| wer_real_raw | 0.265 |
| wer_real_gated | 0.083 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_gated_median_item | 0.067 |
| wer_real_raw_median_item | 0.171 |
| wer_real_gated_median_item | 0.057 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_gated | 2.062 |
| target_frames_synthetic.precision | 0.915 |
| target_frames_synthetic.recall | 0.943 |
| target_frames_synthetic.f1 | 0.928 |
| target_frames_real.precision | 0.991 |
| target_frames_real.recall | 0.899 |
| target_frames_real.f1 | 0.943 |
| channel0_drift_rate | 0 |

## Notes

- Algorithmic latency = 100 ms output frame + 9-frame conv delay (900 ms) + 70 ms feature splicing context.
- Enrollment prefeed: enrollment + 0.3 s silence + mixture; target = speaker channel most active over the enrollment frames; channel0_drift = 1 if that channel is not channel 0.
- Input resampled 16 -> 8 kHz (the model is trained on 8 kHz). Activity threshold 0.5.
