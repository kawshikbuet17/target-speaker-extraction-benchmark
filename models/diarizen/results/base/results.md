# Results: DiariZen base + enrollment pick (best speaker)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: BUT-FIT/diarizen-wavlm-base-s80-md (DiariZen commit 844f555): WavLM-base-s80 + Conformer EEND segmentation, WeSpeaker ResNet34-LM, VBx clustering; shipped config
- Params: 31808011 (measured)  Disk: 228.91 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 1.477 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 41.761 |
| RTF | 0.213 |
| RTFx | 4.69 |
| Algorithmic latency | whole file (offline clustering) |
| Peak GPU mem (MB) | 6782 |
| Peak RAM (MB) | 2098.1 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 4.64 |
| si_sdri_db | 0.713 |
| si_sdri_db_by_sir.0 | 0.864 |
| si_sdri_db_by_sir.5 | 0.964 |
| si_sdri_db_by_sir.10 | 0.311 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_gated | 0.215 |
| wer_real_raw | 0.265 |
| wer_real_gated | 0.096 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_gated_median_item | 0.069 |
| wer_real_raw_median_item | 0.171 |
| wer_real_gated_median_item | 0.045 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_gated | 6.702 |
| target_frames_synthetic.precision | 0.809 |
| target_frames_synthetic.recall | 0.979 |
| target_frames_synthetic.f1 | 0.886 |
| target_frames_real.precision | 0.957 |
| target_frames_real.recall | 0.916 |
| target_frames_real.f1 | 0.936 |

## Not measured

- chunk_compute_ms: offline (whole file)

## Notes

- Params = DiariZen segmentation (WavLM + Conformer) + WeSpeaker ResNet34-LM.
- Target pick: best speaker only. Each speaker's audio (up to 20 s) embedded with the pipeline's WeSpeaker model and compared with the enrollment embedding.
- Speaker count automatic; overlap-aware output.
