# Results: 3D-Speaker diarization + enrollment pick (cos >= tau)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: 3D-Speaker infer_diarization (commit 065629c): FSMN VAD + CAM++ zh-en advanced + spectral clustering, include_overlap=False
- Params: 6848544 (measured)  Disk: 33 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 6.947 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 3.824 |
| RTF | 0.02 |
| RTFx | 51.2 |
| Algorithmic latency | whole file (offline clustering) |
| Peak GPU mem (MB) | 618 |
| Peak RAM (MB) | 1787.2 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 4.112 |
| si_sdri_db | 0.185 |
| si_sdri_db_by_sir.0 | -0.034 |
| si_sdri_db_by_sir.5 | 0.271 |
| si_sdri_db_by_sir.10 | 0.317 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_gated | 0.317 |
| wer_real_raw | 0.265 |
| wer_real_gated | 0.061 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_gated_median_item | 0.215 |
| wer_real_raw_median_item | 0.171 |
| wer_real_gated_median_item | 0.046 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_gated | 0.773 |
| target_frames_synthetic.precision | 0.738 |
| target_frames_synthetic.recall | 0.917 |
| target_frames_synthetic.f1 | 0.818 |
| target_frames_real.precision | 0.978 |
| target_frames_real.recall | 0.989 |
| target_frames_real.f1 | 0.983 |

## Not measured

- chunk_compute_ms: offline (whole file)
- overlap_mode: include_overlap needs gated pyannote/segmentation-3.0 (HF 403 at test time)

## Notes

- Params = CAM++ zh-en advanced + FSMN VAD.
- Target pick: every speaker with cosine >= tau = 0.3939 (EER point on clean trials).
- Speaker count automatic (spectral clustering, pval 0.012, max 15).
