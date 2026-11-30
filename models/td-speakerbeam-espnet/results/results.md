# Results: TD-SpeakerBeam (ESPnet, wsj0-2mix) + RawNet3

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: wyz/td_speakerbeam_with_rawnet3_on_wsj0_2mix (100epoch) + espnet/voxcelebs12_rawnet3 (L2-normalized 192-dim embedding of the 16 kHz enrollment)
- Params: 41469123 (measured)  Disk: 167.16 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 12.807 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 4.482 |
| RTF | 0.023 |
| RTFx | 43.68 |
| Algorithmic latency | whole file (non-causal TCN) |
| Peak GPU mem (MB) | 3226 |
| Peak RAM (MB) | 1421.8 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | -7.746 |
| si_sdri_db | -11.673 |
| si_sdri_db_by_sir.0 | -11.557 |
| si_sdri_db_by_sir.5 | -6.028 |
| si_sdri_db_by_sir.10 | -17.434 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_processed | 0.695 |
| wer_real_raw | 0.265 |
| wer_real_processed | 1.014 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_processed_median_item | 0.831 |
| wer_real_raw_median_item | 0.171 |
| wer_real_processed_median_item | 0.963 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_processed | 78.364 |

## Notes

- Params: TD-SpeakerBeam 12,936,257 + RawNet3 28,532,866.
- 8 kHz model: input resampled 16->8 kHz, output 8->16 kHz (no content above 4 kHz).
- The enrollment embedding must be L2-normalized; raw RawNet3 vectors give garbage output (SI-SDR about -50 dB).
