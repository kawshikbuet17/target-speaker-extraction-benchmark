# Results: Streaming Sortformer 4spk v2.1 + enrollment prefeed (ultra_low)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: nvidia/diar_streaming_sortformer_4spk-v2.1 (.nemo, NeMo Speech @ 3.1.0+085f576a78), streaming config 'ultra_low': spkcache 188, fifo 188, chunk 3, right context 1, update period 144 (80 ms frames)
- Params: 117693960 (measured)  Disk: 471.37 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 14.726 |
| Mode | streaming |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 152.625 |
| RTF | 0.779 |
| RTFx | 1.28 |
| Chunk (ms) | 240 |
| Lookahead (ms) | 80 |
| Algorithmic latency (ms) | 320 |
| Chunk compute mean/p50/p95/max (ms) | 171.631 / 180.631 / 253.536 / 265.757 |
| First-output latency (ms) | 402.78 |
| Real-time OK (p95 < chunk) | False |
| Peak GPU mem (MB) | 1346 |
| Peak RAM (MB) | 2048.5 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 5.112 |
| si_sdri_db | 1.185 |
| si_sdri_db_by_sir.0 | 0.816 |
| si_sdri_db_by_sir.5 | 1.475 |
| si_sdri_db_by_sir.10 | 1.263 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_gated | 0.121 |
| wer_real_raw | 0.265 |
| wer_real_gated | 0.106 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_gated_median_item | 0.062 |
| wer_real_raw_median_item | 0.171 |
| wer_real_gated_median_item | 0.046 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_gated | 0.773 |
| target_frames_synthetic.precision | 0.972 |
| target_frames_synthetic.recall | 0.924 |
| target_frames_synthetic.f1 | 0.947 |
| target_frames_real.precision | 0.995 |
| target_frames_real.recall | 0.878 |
| target_frames_real.f1 | 0.933 |
| channel0_drift_rate | 0.029 |

## Notes

- Algorithmic latency = chunk (240 ms) + right context (80 ms), as on the model card.
- Enrollment prefeed: enrollment + 0.3 s silence + mixture through one streaming session; target = speaker channel most active over the enrollment frames; channel0_drift = 1 if that channel is not channel 0.
- Output resolution 80 ms. Activity threshold 0.5. Features for the whole input are computed first (mel only, cheap), then the chunk loop runs; per-chunk compute = one forward_streaming_step.
- first_output = compute of the first step that outputs a mixture frame (prefeed already done).
- T4 attention shim: sdpa (only used if the model calls FlexAttention; NeMo's compiled kernel does not fit the T4's shared memory, so SDPA under the same mask is used instead).
