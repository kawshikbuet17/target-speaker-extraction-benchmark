# Results: multitalker-parakeet-streaming-0.6b-v1 + Sortformer v2.1 + enrollment prefeed

- Status: done
- Device: cuda (Tesla T4), precision amp (autocast, card default), CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: nvidia/multitalker-parakeet-streaming-0.6b-v1 + nvidia/diar_streaming_sortformer_4spk-v2.1 (NeMo Speech @ 085f576), card defaults (att_context_size [70, 13], Sortformer chunk 6 / right context 7)
- Params: 739977225 (measured)  Disk: 2961.19 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 44.626 |
| Mode | streaming |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 90.819 |
| RTF | 0.464 |
| RTFx | 2.16 |
| Chunk (ms) | 1120 |
| Lookahead (ms) | 0 |
| Algorithmic latency (ms) | 1120 |
| Chunk compute mean/p50/p95/max (ms) | 412.7 / 451.722 / 517.527 / 547.535 |
| First-output latency (ms) | 1553.75 |
| Real-time OK (p95 < chunk) | True |
| Peak GPU mem (MB) | 5918 |
| Peak RAM (MB) | 4063.4 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| wer_synthetic_tsasr | 0.122 |
| wer_synthetic_raw | 0.313 |
| wer_real_tsasr | 0.185 |
| wer_real_raw | 0.265 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_tsasr | 1.031 |

## Notes

- Params: ASR 622,283,265 + Sortformer v2.1 117,693,960.
- Enrollment prefeed: enrollment + 0.3 s silence + mixture in one streaming session. Target = speaker whose sentences cover the enrollment most; transcript = that speaker's words after the enrollment.
- Output is segment-level (start/end). sent_break_sec = 0 makes one segment per streaming update; words are spread evenly over each segment, so word times (used for the leakage metric and to drop enrollment words) are approximate to about one step (1.12 s).
- Algorithmic latency = one cache-aware chunk (1120 ms; the 13-frame right context is inside it). T4 attention shim: sdpa.
