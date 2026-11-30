# Results: SoloSpeech (generative TSE)

- Status: skipped (too slow for this GPU: RTF ~29 on the T4 (full test set would need ~5-6 h); skipped by owner decision)
- Device: None (None), precision None, CPU threads None
- Test set: None (None items, manifest None)
- Variants tested: OpenSound/SoloSpeech-models @ a20eb37, repo dae8bec scripts/test_v2.py settings (200 DDIM steps, 4 candidates)
- Params: 596325417 (measured)  Disk: not measured MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | not measured |
| Mode | not measured |
| Audio (s, timing subset) | not measured |
| Processing (s, median of 3) | not measured |
| RTF | not measured |
| RTFx | not measured |
| Algorithmic latency | not measured |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | not measured |

## Not measured

- all: full benchmark skipped (owner decision) because of run time; only a one-file smoke test was run (see notes)

## Notes

- Smoke test, syn_009 (11.2 s, 2 windows of 10 s): SI-SDR 5.0 dB (mixture) -> 21.4 dB; 324.3 s processing on a throttled Tesla T4 (RTF ~29); peak torch GPU memory 6.1 GB; load 28.2 s.
- Params = compressor 49,261,169 + extractor 474,096,000 + corrector 65,623,352 + ECAPA rerank 7,344,896.
