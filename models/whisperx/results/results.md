# Results: WhisperX (large-v3-turbo + community-1) target transcript

- Status: done
- Device: cuda (Tesla T4), precision fp16 (ASR), fp32 (alignment, diarization), CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: whisperx 3.8.6: faster-whisper large-v3-turbo fp16 (batch 16) + wav2vec2 alignment + pyannote speaker-diarization-community-1; target = speaker closest to the enrollment
- Params: 8107601 (measured)  Disk: 32.82 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 14.172 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 52.547 |
| RTF | 0.268 |
| RTFx | 3.73 |
| Algorithmic latency | whole file (offline ASR + clustering) |
| Peak GPU mem (MB) | 5634 |
| Peak RAM (MB) | 2563.5 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| wer_synthetic_tsasr | 0.622 |
| wer_synthetic_raw | 0.313 |
| wer_real_tsasr | 0.085 |
| wer_real_raw | 0.265 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_tsasr | 1.289 |

## Notes

- Params = diarization only (segmentation-3.0 + WeSpeaker, 8,107,601); Whisper large-v3-turbo (~809M, card) and the wav2vec2 aligner (94,393,245) are not counted.
- Its own Whisper is the same model as the scoring reference (large-v3-turbo), but with batched decoding and WhisperX's VAD, so the raw WER is not identical to the reference.
