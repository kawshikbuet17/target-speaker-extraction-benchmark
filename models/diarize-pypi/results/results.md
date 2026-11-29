# Results: diarize (PyPI) + enrollment pick

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: diarize 0.1.2 (Silero VAD + WeSpeaker ResNet34-LM ONNX + GMM-BIC + spectral clustering)
- Params: 6873921 (measured)  Disk: 26.53 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.097 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 48.487 |
| RTF | 0.248 |
| RTFx | 4.04 |
| Algorithmic latency | whole file (offline clustering) |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 784.9 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | -7.297 |
| si_sdri_db | -11.225 |
| si_sdri_db_by_sir.0 | -7.116 |
| si_sdri_db_by_sir.5 | -11.488 |
| si_sdri_db_by_sir.10 | -15.07 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_gated | 0.83 |
| wer_real_raw | 0.265 |
| wer_real_gated | 0.481 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_gated_median_item | 0.814 |
| wer_real_raw_median_item | 0.171 |
| wer_real_gated_median_item | 0.663 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_gated | 3.351 |
| target_frames_synthetic.precision | 0.895 |
| target_frames_synthetic.recall | 0.184 |
| target_frames_synthetic.f1 | 0.305 |
| target_frames_real.precision | 0.984 |
| target_frames_real.recall | 0.524 |
| target_frames_real.f1 | 0.684 |

## Not measured

- peak_gpu_mb: CPU-only package
- chunk_compute_ms: offline (whole file)

## Notes

- Params = WeSpeaker ResNet34-LM ONNX + Silero VAD 16 kHz sub-model.
- Target pick: embed up to 20 s of each diarized speaker with the same WeSpeaker ONNX model; keep the speaker with the highest cosine to the enrollment.
- Auto speaker count (GMM-BIC). One label per time (no overlap).
