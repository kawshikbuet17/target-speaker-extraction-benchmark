# Results: pyannote speaker-diarization-community-1 + enrollment pick (cos >= tau)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: pyannote/speaker-diarization-community-1 via pyannote.audio 4.1.1 (segmentation-3.0 + WeSpeaker ResNet34-LM + agglomerative clustering), default hyper-parameters
- Params: 8107601 (measured)  Disk: 32.82 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 2.169 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 20.194 |
| RTF | 0.103 |
| RTFx | 9.7 |
| Algorithmic latency | whole file (offline clustering) |
| Peak GPU mem (MB) | 2830 |
| Peak RAM (MB) | 1765.6 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 4.07 |
| si_sdri_db | 0.143 |
| si_sdri_db_by_sir.0 | 0.312 |
| si_sdri_db_by_sir.5 | -0.342 |
| si_sdri_db_by_sir.10 | 0.458 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_gated | 0.323 |
| wer_real_raw | 0.265 |
| wer_real_gated | 0.071 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_gated_median_item | 0.254 |
| wer_real_raw_median_item | 0.171 |
| wer_real_gated_median_item | 0.039 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_gated | 1.804 |
| target_frames_synthetic.precision | 0.762 |
| target_frames_synthetic.recall | 0.979 |
| target_frames_synthetic.f1 | 0.857 |
| target_frames_real.precision | 0.982 |
| target_frames_real.recall | 0.913 |
| target_frames_real.f1 | 0.946 |

## Not measured

- chunk_compute_ms: offline (whole file)

## Notes

- Params = segmentation-3.0 + WeSpeaker ResNet34-LM.
- Target pick: every speaker with cosine >= tau = 0.4095 (EER point on clean trials). Speaker centroids = DiarizeOutput.speaker_embeddings (overlap-aware speaker_diarization used); enrollment embedded with the pipeline's embedding model.
- Speaker count automatic; overlap-aware output.
