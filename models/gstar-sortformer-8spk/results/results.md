# Results: G-STAR Streaming Sortformer 8spk v0 + enrollment prefeed (low)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: G-STAR-SA-ASR/gstar_streaming_sortformer_8spk_v0 (nemo, NeMo Speech @ 3.1.0+085f576a78), streaming config 'low': spkcache 188, fifo 188, chunk 6, right context 7, update period 144 (80 ms frames)
- Params: 117696272 (measured)  Disk: 471.39 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 15.17 |
| Mode | streaming |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 79.138 |
| RTF | 0.404 |
| RTFx | 2.47 |
| Chunk (ms) | 480 |
| Lookahead (ms) | 560 |
| Algorithmic latency (ms) | 1040 |
| Chunk compute mean/p50/p95/max (ms) | 176.358 / 181.302 / 255.869 / 312.523 |
| First-output latency (ms) | 1138.64 |
| Real-time OK (p95 < chunk) | True |
| Peak GPU mem (MB) | 1346 |
| Peak RAM (MB) | 2181.9 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 4.137 |
| si_sdri_db | 0.21 |
| si_sdri_db_by_sir.0 | 0.395 |
| si_sdri_db_by_sir.5 | 1.711 |
| si_sdri_db_by_sir.10 | -1.478 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_gated | 0.196 |
| wer_real_raw | 0.265 |
| wer_real_gated | 0.082 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_gated_median_item | 0.052 |
| wer_real_raw_median_item | 0.171 |
| wer_real_gated_median_item | 0.06 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_gated | 1.031 |
| target_frames_synthetic.precision | 0.95 |
| target_frames_synthetic.recall | 0.883 |
| target_frames_synthetic.f1 | 0.915 |
| target_frames_real.precision | 0.994 |
| target_frames_real.recall | 0.93 |
| target_frames_real.f1 | 0.961 |
| channel0_drift_rate | 0.029 |

## Notes

- Algorithmic latency = chunk (480 ms) + right context (560 ms), as on the model card.
- Enrollment prefeed: enrollment + 0.3 s silence + mixture through one streaming session; target = speaker channel most active over the enrollment frames; channel0_drift = 1 if that channel is not channel 0.
- Output resolution 80 ms. Activity threshold 0.5. Features for the whole input are computed first (mel only, cheap), then the chunk loop runs; per-chunk compute = one forward_streaming_step.
- first_output = compute of the first step that outputs a mixture frame (prefeed already done).
- T4 attention shim: sdpa (only used if the model calls FlexAttention; NeMo's compiled kernel does not fit the T4's shared memory, so SDPA under the same mask is used instead).
