# Results: pyannote speaker-diarization-3.1 + enrollment pick (cos >= tau)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: pyannote/speaker-diarization-3.1 via pyannote.audio 3.3.2 (segmentation-3.0 + WeSpeaker ResNet34-LM + agglomerative clustering), default hyper-parameters
- Params: 8107601 (measured)  Disk: 26.65 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 2.09 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 19.864 |
| RTF | 0.101 |
| RTFx | 9.86 |
| Algorithmic latency | whole file (offline clustering) |
| Peak GPU mem (MB) | 2830 |
| Peak RAM (MB) | 1573.9 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 3.609 |
| si_sdri_db | -0.319 |
| si_sdri_db_by_sir.0 | 0.853 |
| si_sdri_db_by_sir.5 | -3.079 |
| si_sdri_db_by_sir.10 | 1.27 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_gated | 0.297 |
| wer_real_raw | 0.265 |
| wer_real_gated | 0.065 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_gated_median_item | 0.08 |
| wer_real_raw_median_item | 0.171 |
| wer_real_gated_median_item | 0.039 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_gated | 0.773 |
| target_frames_synthetic.precision | 0.878 |
| target_frames_synthetic.recall | 0.939 |
| target_frames_synthetic.f1 | 0.907 |
| target_frames_real.precision | 0.99 |
| target_frames_real.recall | 0.914 |
| target_frames_real.f1 | 0.95 |

## Not measured

- chunk_compute_ms: offline (whole file)

## Notes

- Params = segmentation-3.0 + WeSpeaker ResNet34-LM.
- Target pick: every speaker with cosine >= tau = 0.4095 (EER point on clean trials). Speaker centroids from return_embeddings=True; enrollment embedded with the pipeline's embedding model.
- Speaker count automatic; overlap-aware output.
