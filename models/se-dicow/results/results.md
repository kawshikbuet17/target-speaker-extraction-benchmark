# Results: SE-DiCoW on DiariZen-Large (enrollment pick)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: BUT-FIT/SE-DiCoW @ 470fce9 (transformers 4.55, trust_remote_code), fp32, generation_config defaults; diarization: DiariZen-Large outputs from ../diarizen
- Params: 1101790728 (measured)  Disk: 4413.13 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 3.46 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 127.673 |
| RTF | 0.652 |
| RTFx | 1.53 |
| Algorithmic latency | whole file (offline: needs the full diarization; decodes 30 s windows) |
| Peak GPU mem (MB) | 5626 |
| Peak RAM (MB) | 4981.2 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| wer_synthetic_tsasr | 0.294 |
| wer_synthetic_raw | 0.313 |
| wer_real_tsasr | 0.118 |
| wer_real_raw | 0.265 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_tsasr | 5.413 |

## Not measured

- diarization_time: DiariZen-Large runs separately (../diarizen); its RTF is not included here

## Notes

- STNO masks (silence / target / non-target / overlap at 50 Hz) built from the DiariZen diarization, as in the DiCoW repo's pipeline.py; one decoding per diarized speaker; the target = DiariZen speaker with the best enrollment cosine.
- Self-enrollment as in the DiCoW repo: for each speaker the 30 s window where it talks alone most is passed as the enrollment (cross-attention). Our enrollment clip is only used to pick the target speaker.
- Word times are spread evenly inside Whisper timestamp segments (approximate; used for the leakage metric).
