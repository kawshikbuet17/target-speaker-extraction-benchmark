# Results: DiariZen large + enrollment pick (cos >= tau)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: BUT-FIT/diarizen-wavlm-large-s80-md (DiariZen commit 844f555): WavLM-large-s80 + Conformer EEND segmentation, WeSpeaker ResNet34-LM, VBx clustering; shipped config
- Params: 76087406 (measured)  Disk: 583.33 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 2.752 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 42.33 |
| RTF | 0.216 |
| RTFx | 4.63 |
| Algorithmic latency | whole file (offline clustering) |
| Peak GPU mem (MB) | 13472 |
| Peak RAM (MB) | 2230 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 4.57 |
| si_sdri_db | 0.643 |
| si_sdri_db_by_sir.0 | 1.054 |
| si_sdri_db_by_sir.5 | 0.758 |
| si_sdri_db_by_sir.10 | 0.117 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_gated | 0.207 |
| wer_real_raw | 0.265 |
| wer_real_gated | 0.1 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_gated_median_item | 0.032 |
| wer_real_raw_median_item | 0.171 |
| wer_real_gated_median_item | 0.045 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_gated | 9.022 |
| target_frames_synthetic.precision | 0.765 |
| target_frames_synthetic.recall | 0.971 |
| target_frames_synthetic.f1 | 0.856 |
| target_frames_real.precision | 0.839 |
| target_frames_real.recall | 0.925 |
| target_frames_real.f1 | 0.879 |

## Not measured

- chunk_compute_ms: offline (whole file)

## Notes

- Params = DiariZen segmentation (WavLM + Conformer) + WeSpeaker ResNet34-LM.
- Target pick: every speaker with cosine >= tau = 0.4095 (EER point on clean trials). Each speaker's audio (up to 20 s) embedded with the pipeline's WeSpeaker model and compared with the enrollment embedding.
- Speaker count automatic; overlap-aware output.
