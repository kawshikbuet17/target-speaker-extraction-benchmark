# Results: WhisperLiveKit (faster-whisper large-v3-turbo + Sortformer v2) + enrollment prefeed

- Status: done
- Device: cuda (Tesla T4), precision auto (CTranslate2 compute_type=auto) / fp32 (Sortformer), CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: whisperlivekit 0.2.28, backend faster-whisper, policy localagreement, model large-v3-turbo, lan en, diarization sortformer (nvidia/diar_streaming_sortformer_4spk-v2, WLK's own settings)
- Params: not measured (None)  Disk: not measured MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 19.787 |
| Mode | streaming |
| Audio (s, timing subset) | 1005.61 |
| Processing (s, median of 3) | not measured |
| RTF | not measured |
| RTFx | not measured |
| Algorithmic latency | LocalAgreement: a word is committed once two Whisper passes agree; see commit latency |
| Peak GPU mem (MB) | 2178 |
| Peak RAM (MB) | 2921.8 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| wer_synthetic_tsasr | 0.48 |
| wer_synthetic_raw | 0.313 |
| wer_real_tsasr | 0.258 |
| wer_real_raw | 0.265 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_tsasr | 7.733 |

## Not measured

- rtf: real-time playback (wall time = audio time); see word_commit_latency_s and flush_after_end_s
- params: framework: Whisper large-v3-turbo (809M, card) + Sortformer v2 (~117M); not counted
- chunk_compute_ms: WLK runs ASR and diarization in its own async loop; per-call ASR time is in asr_call_ms

## Notes

- Enrollment prefeed: enrollment + 0.3 s silence + mixture in one session. Target = diarization label owning most token time inside the enrollment; the target transcript = that label's words after the enrollment.
- Word commit latency = stream-clock time when a word first appears in the output minus the word's end time in the audio.
- SimulStreaming (WLK's default policy, dual-licensed) was not used; LocalAgreement with faster-whisper instead.
- Same Whisper model as the reference ASR, but WLK's own settings (streaming buffer, its own VAD/VAC).
