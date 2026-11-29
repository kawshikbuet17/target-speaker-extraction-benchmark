# Results: diart + enrollment prefeed (seg-3.0 + WeSpeaker R34-LM)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: diart 0.9.2: pyannote/segmentation-3.0 + pyannote/wespeaker-voxceleb-resnet34-LM, duration 5 s, step 0.5 s, latency 0.5 s, default tau/rho/delta
- Params: 8107601 (measured)  Disk: 26.65 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 1.767 |
| Mode | streaming |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 55.088 |
| RTF | 0.281 |
| RTFx | 3.55 |
| Chunk (ms) | 500 |
| Lookahead (ms) | 0 |
| Algorithmic latency (ms) | 500 |
| Chunk compute mean/p50/p95/max (ms) | 117.09 / 168.601 / 172.262 / 179.709 |
| First-output latency (ms) | 659.5 |
| Real-time OK (p95 < chunk) | True |
| Peak GPU mem (MB) | 264 |
| Peak RAM (MB) | 1317.7 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 2.198 |
| si_sdri_db | -1.729 |
| si_sdri_db_by_sir.0 | -2.399 |
| si_sdri_db_by_sir.5 | -0.768 |
| si_sdri_db_by_sir.10 | -2.021 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_gated | 0.422 |
| wer_real_raw | 0.265 |
| wer_real_gated | 0.114 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_gated_median_item | 0.396 |
| wer_real_raw_median_item | 0.171 |
| wer_real_gated_median_item | 0.062 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_gated | 3.093 |
| target_frames_synthetic.precision | 0.827 |
| target_frames_synthetic.recall | 0.767 |
| target_frames_synthetic.f1 | 0.796 |
| target_frames_real.precision | 0.96 |
| target_frames_real.recall | 0.9 |
| target_frames_real.f1 | 0.929 |
| channel0_drift_rate | 0.029 |

## Notes

- Enrollment prefeed: enrollment + 0.3 s silence + mixture; target = diart label with most speech inside the enrollment span. channel0_drift = 1 if that label is not speaker0.
- Chunk stats = live mixture steps only; RTF includes the prefeed.
- Algorithmic latency = diart latency setting (0.5 s); each output covers the newest 0.5 s step.
