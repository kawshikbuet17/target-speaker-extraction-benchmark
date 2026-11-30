# Results: pyannote speech-separation-ami-1.0 (diarization gate, enrollment pick on sources)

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
| si_sdr_db | 3.202 |
| si_sdri_db | -0.725 |
| si_sdri_db_by_sir.0 | -1.751 |
| si_sdri_db_by_sir.5 | -0.516 |
| si_sdri_db_by_sir.10 | 0.091 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_gated | 0.272 |
| wer_real_raw | 0.265 |
| wer_real_gated | 0.104 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_gated_median_item | 0.232 |
| wer_real_raw_median_item | 0.171 |
| wer_real_gated_median_item | 0.054 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_gated | 9.795 |
| target_frames_synthetic.precision | 0.729 |
| target_frames_synthetic.recall | 0.89 |
| target_frames_synthetic.f1 | 0.801 |
| target_frames_real.precision | 0.917 |
| target_frames_real.recall | 0.992 |
| target_frames_real.f1 | 0.953 |

## Not measured

- chunk_compute_ms: offline (whole file)

## Notes

- Params: ToTaToNet 319,266,050 (WavLM-based) + SpeechBrain ECAPA 22,150,912.
- Gate: diarization segments of the speaker whose separated source has the highest cosine to the enrollment (pipeline's own SpeechBrain ECAPA).
