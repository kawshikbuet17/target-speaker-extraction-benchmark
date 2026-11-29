# Results: Streaming Sortformer 4spk v2.1 + enrollment prefeed (low)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: nvidia/diar_streaming_sortformer_4spk-v2.1 (.nemo, NeMo Speech @ 3.1.0+085f576a78), streaming config 'low': spkcache 188, fifo 188, chunk 6, right context 7, update period 144 (80 ms frames)
- Params: 117693960 (measured)  Disk: 471.37 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 14.006 |
| Mode | streaming |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 78.51 |
| RTF | 0.401 |
| RTFx | 2.49 |
| Chunk (ms) | 480 |
| Lookahead (ms) | 560 |
| Algorithmic latency (ms) | 1040 |
| Chunk compute mean/p50/p95/max (ms) | 176.16 / 181.262 / 255.039 / 312.559 |
| First-output latency (ms) | 1137.04 |
| Real-time OK (p95 < chunk) | True |
| Peak GPU mem (MB) | 1346 |
| Peak RAM (MB) | 2172.1 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 5.456 |
| si_sdri_db | 1.529 |
| si_sdri_db_by_sir.0 | 1.089 |
| si_sdri_db_by_sir.5 | 2.221 |
| si_sdri_db_by_sir.10 | 1.277 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_gated | 0.073 |
| wer_real_raw | 0.265 |
| wer_real_gated | 0.101 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_gated_median_item | 0.047 |
| wer_real_raw_median_item | 0.171 |
| wer_real_gated_median_item | 0.041 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_gated | 0.773 |
| target_frames_synthetic.precision | 0.974 |
| target_frames_synthetic.recall | 0.947 |
| target_frames_synthetic.f1 | 0.961 |
| target_frames_real.precision | 0.996 |
| target_frames_real.recall | 0.889 |
| target_frames_real.f1 | 0.94 |
| channel0_drift_rate | 0.029 |

## Notes

- Algorithmic latency = chunk (480 ms) + right context (560 ms), as on the model card.
- Enrollment prefeed: enrollment + 0.3 s silence + mixture through one streaming session; target = speaker channel most active over the enrollment frames; channel0_drift = 1 if that channel is not channel 0.
- Output resolution 80 ms. Activity threshold 0.5. Features for the whole input are computed first (mel only, cheap), then the chunk loop runs; per-chunk compute = one forward_streaming_step.
- first_output = compute of the first step that outputs a mixture frame (prefeed already done).
- T4 attention shim: sdpa (only used if the model calls FlexAttention; NeMo's compiled kernel does not fit the T4's shared memory, so SDPA under the same mask is used instead).
