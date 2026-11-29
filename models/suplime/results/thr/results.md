# Results: SUPlime + enrollment pick (cos >= tau)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: rewayai/suplime (rev d2e7f59; WavLM-Base+ segmentation + SimAM-ResNet34 VoxBlink2 embedding, centroid agglomerative clustering, threshold 0.72), shipped hyper-parameters
- Params: 139536967 (measured)  Disk: 558.44 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 3.584 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 150.652 |
| RTF | 0.769 |
| RTFx | 1.3 |
| Algorithmic latency | whole file (offline clustering) |
| Peak GPU mem (MB) | 11300 |
| Peak RAM (MB) | 2928.8 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 4.101 |
| si_sdri_db | 0.173 |
| si_sdri_db_by_sir.0 | 0.276 |
| si_sdri_db_by_sir.5 | 0.118 |
| si_sdri_db_by_sir.10 | 0.126 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_gated | 0.281 |
| wer_real_raw | 0.265 |
| wer_real_gated | 0.073 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_gated_median_item | 0.123 |
| wer_real_raw_median_item | 0.171 |
| wer_real_gated_median_item | 0.06 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_gated | 0.773 |
| target_frames_synthetic.precision | 0.732 |
| target_frames_synthetic.recall | 0.989 |
| target_frames_synthetic.f1 | 0.841 |
| target_frames_real.precision | 0.984 |
| target_frames_real.recall | 0.937 |
| target_frames_real.f1 | 0.96 |

## Not measured

- chunk_compute_ms: offline (whole file)

## Notes

- Params = SUPlime segmentation (WavLM-Base+) + embedding (measured from the loaded pipeline).
- Target pick: every speaker with cosine >= tau = 0.4482 (EER point on clean trials). Speaker centroids = DiarizeOutput.speaker_embeddings (overlap-aware speaker_diarization used); enrollment embedded with the pipeline's embedding model.
- Speaker count automatic; overlap-aware output.
