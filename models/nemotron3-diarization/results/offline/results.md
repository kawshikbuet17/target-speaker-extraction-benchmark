# Results: Nemotron 3 Diarization + enrollment prefeed (offline)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: nvidia/Nemotron-3-Diarization (.nemo, NeMo Speech @ 3.1.0+085f576a78), streaming config 'offline': spkcache 264, fifo 40, chunk 340, right context 40, update period 300 (80 ms frames)
- Params: 99230547 (measured)  Disk: 198.68 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 13.443 |
| Mode | streaming |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 0.777 |
| RTF | 0.004 |
| RTFx | 251.83 |
| Chunk (ms) | 27200 |
| Lookahead (ms) | 3200 |
| Algorithmic latency (ms) | 30400 |
| Chunk compute mean/p50/p95/max (ms) | 61.671 / 60.702 / 78.798 / 83.758 |
| First-output latency (ms) | 30457.96 |
| Real-time OK (p95 < chunk) | True |
| Peak GPU mem (MB) | 822 |
| Peak RAM (MB) | 2115.6 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 5.775 |
| si_sdri_db | 1.848 |
| si_sdri_db_by_sir.0 | 1.771 |
| si_sdri_db_by_sir.5 | 2.254 |
| si_sdri_db_by_sir.10 | 1.52 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_gated | 0.098 |
| wer_real_raw | 0.265 |
| wer_real_gated | 0.059 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_gated_median_item | 0.033 |
| wer_real_raw_median_item | 0.171 |
| wer_real_gated_median_item | 0.035 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_gated | 0.773 |
| target_frames_synthetic.precision | 0.975 |
| target_frames_synthetic.recall | 0.964 |
| target_frames_synthetic.f1 | 0.969 |
| target_frames_real.precision | 0.998 |
| target_frames_real.recall | 0.905 |
| target_frames_real.f1 | 0.949 |
| channel0_drift_rate | 0 |

## Notes

- Algorithmic latency = chunk (27200 ms) + right context (3200 ms), as on the model card.
- Enrollment prefeed: enrollment + 0.3 s silence + mixture through one streaming session; target = speaker channel most active over the enrollment frames; channel0_drift = 1 if that channel is not channel 0.
- Output resolution 10 ms. Activity threshold 0.5. Features for the whole input are computed first (mel only, cheap), then the chunk loop runs; per-chunk compute = one forward_streaming_step.
- first_output = compute of the first step that outputs a mixture frame (prefeed already done).
- T4 attention shim: sdpa. NeMo's compiled FlexAttention kernel needs more shared memory than the T4 has; it is replaced by SDPA under the same mask (checked equal to eager flex_attention: max |diff| 2e-6).
