# Results: sherpa-onnx diarization + enrollment pick (best speaker)

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32 (ONNX Runtime), CPU threads 1
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: sherpa-onnx 2.0.3: pyannote segmentation-3.0 ONNX + 3D-Speaker CAM++ VoxCeleb ONNX, fast clustering threshold 0.5
- Params: 8729279 (measured)  Disk: 35.59 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 1.365 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 33.188 |
| RTF | 0.169 |
| RTFx | 5.9 |
| Algorithmic latency | whole file (offline clustering) |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 387.3 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 4.197 |
| si_sdri_db | 0.269 |
| si_sdri_db_by_sir.0 | -0.37 |
| si_sdri_db_by_sir.5 | 0.388 |
| si_sdri_db_by_sir.10 | 0.789 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_gated | 0.246 |
| wer_real_raw | 0.265 |
| wer_real_gated | 0.097 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_gated_median_item | 0.133 |
| wer_real_raw_median_item | 0.171 |
| wer_real_gated_median_item | 0.041 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_gated | 0.773 |
| target_frames_synthetic.precision | 0.829 |
| target_frames_synthetic.recall | 0.945 |
| target_frames_synthetic.f1 | 0.883 |
| target_frames_real.precision | 0.998 |
| target_frames_real.recall | 0.894 |
| target_frames_real.f1 | 0.943 |

## Not measured

- peak_gpu_mb: CPU build
- chunk_compute_ms: offline (whole file)

## Notes

- Params = segmentation-3.0 ONNX + CAM++ ONNX.
- Target pick: best speaker only.
- Speaker count automatic (clustering threshold 0.5, sherpa-onnx default).
