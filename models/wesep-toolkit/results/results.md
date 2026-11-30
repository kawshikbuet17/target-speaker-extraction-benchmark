# Results: WeSep pretrained BSRNN + ECAPA (VoxCeleb1)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: bsrnn_ecapa_vox1.tar.gz (WeSep model hub; code wenet-e2e/wesep wesep_2024 @ 4c899c4)
- Params: 27617800 (measured)  Disk: 282.63 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 4.722 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 10.528 |
| RTF | 0.054 |
| RTFx | 18.6 |
| Algorithmic latency | whole file (non-causal BSRNN) |
| Peak GPU mem (MB) | 14236 |
| Peak RAM (MB) | 1383.4 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 14.667 |
| si_sdri_db | 10.74 |
| si_sdri_db_by_sir.0 | 10.971 |
| si_sdri_db_by_sir.5 | 11.051 |
| si_sdri_db_by_sir.10 | 10.197 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_processed | 0.108 |
| wer_real_raw | 0.265 |
| wer_real_processed | 0.131 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_processed_median_item | 0.03 |
| wer_real_raw_median_item | 0.171 |
| wer_real_processed_median_item | 0.053 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_processed | 14.951 |

## Notes

- 16 kHz BSRNN, trained with online 2-speaker mixing on VoxCeleb1 (per config.yaml), ECAPA speaker encoder frozen.
- Repo extractor defaults: no VAD on the enrollment, output peak-normalised to 0.9.
- Non-causal: whole file in one call.
