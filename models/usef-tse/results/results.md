# Results: USEF-TFGridNet (wham!)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: ZBang/USEF-TSE chkpt/USEF-TFGridNet/wham! (code commit bdaeb36)
- Params: 15641885 (measured)  Disk: 188.05 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 2.321 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 157.505 |
| RTF | 0.804 |
| RTFx | 1.24 |
| Algorithmic latency | 8 s (8 s processing window (offline model)) |
| Peak GPU mem (MB) | 2896 |
| Peak RAM (MB) | 1076.3 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 4.894 |
| si_sdri_db | 0.966 |
| si_sdri_db_by_sir.0 | 5.703 |
| si_sdri_db_by_sir.5 | 1.153 |
| si_sdri_db_by_sir.10 | -3.957 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_processed | 0.113 |
| wer_real_raw | 0.265 |
| wer_real_processed | 0.292 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_processed_median_item | 0.028 |
| wer_real_raw_median_item | 0.171 |
| wer_real_processed_median_item | 0.285 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_processed | 2.062 |

## Notes

- 8 kHz model: input 16->8 kHz, output 8->16 kHz (no content above 4 kHz).
- 8 s windows with 1 s linear crossfade (TF-GridNet attention grows with length); enrollment is given to each window, so there is no permutation issue.
- The USEF-Laura (generative LM) variant was not run (very large; ask first).
