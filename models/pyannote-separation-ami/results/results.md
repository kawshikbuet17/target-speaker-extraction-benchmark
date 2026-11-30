# Results: pyannote speech-separation-ami-1.0 (separate + ECAPA pick)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: pyannote/speech-separation-ami-1.0 via pyannote.audio 3.3.2 (ToTaToNet / PixIT + SpeechBrain ECAPA clustering), default parameters (leakage_removal on)
- Params: 341416962 (measured)  Disk: 3890.14 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 6.799 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 98.601 |
| RTF | 0.504 |
| RTFx | 1.99 |
| Algorithmic latency | whole file (5 s sliding windows + global clustering) |
| Peak GPU mem (MB) | 3660 |
| Peak RAM (MB) | 5750.3 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | -7.253 |
| si_sdri_db | -11.18 |
| si_sdri_db_by_sir.0 | -6.714 |
| si_sdri_db_by_sir.5 | -10.656 |
| si_sdri_db_by_sir.10 | -16.169 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_processed | 1.375 |
| wer_real_raw | 0.265 |
| wer_real_processed | 0.26 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_processed_median_item | 0.861 |
| wer_real_raw_median_item | 0.171 |
| wer_real_processed_median_item | 0.191 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_processed | 10.053 |
| pick_agrees_with_oracle | 0.833 |
| pick_embedding | speechbrain/spkrec-ecapa-voxceleb (cosine) |

## Not measured

- chunk_compute_ms: offline (whole file)

## Notes

- Params: ToTaToNet 319,266,050 (WavLM-based) + SpeechBrain ECAPA 22,150,912.
- Separate + pick: score.py picks the source with the shared ECAPA (same embedding family as the pipeline).
