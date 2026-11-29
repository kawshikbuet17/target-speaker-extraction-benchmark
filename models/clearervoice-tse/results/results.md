# Results: ClearerVoice-Studio SpEx+ (WSJ0-2mix, 8 kHz)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: HF alibabasglab/log_wsj0-2mix_speech_SpEx-plus_2spk last_best_checkpoint.pt (model code: ClearerVoice-Studio @ 6b3774d)
- Params: 11138734 (measured)  Disk: 134.26 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 1.461 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 3.226 |
| RTF | 0.016 |
| RTFx | 60.69 |
| Algorithmic latency | whole file (non-causal model, gLN over the file) |
| Peak GPU mem (MB) | 2486 |
| Peak RAM (MB) | 894.4 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | -0.095 |
| si_sdri_db | -4.022 |
| si_sdri_db_by_sir.0 | 4.204 |
| si_sdri_db_by_sir.5 | -3.239 |
| si_sdri_db_by_sir.10 | -13.03 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_processed | 0.398 |
| wer_real_raw | 0.265 |
| wer_real_processed | 0.881 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_processed_median_item | 0.126 |
| wer_real_raw_median_item | 0.171 |
| wer_real_processed_median_item | 0.946 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_processed | 54.906 |

## Notes

- 8 kHz model: input 16->8 kHz, output 8->16 kHz (no content above 4 kHz).
- Whole file in one pass (time-domain conv net, memory grows linearly with length).
- Output = decoded_1 (short-window decoder), as in the repo's test path. No input normalization (as in training).
- Trained only on clean WSJ0-2mix (101 speakers, 2-speaker mixtures, no noise).
