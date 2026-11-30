# Results: REAL-TSE baseline tfmap_context_causal_100 (WeSep BSRNN)

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32, CPU threads 1
- Test set: tsebench-v1 (1 items, manifest 0e02e295d6076576)
- Variants tested: tfmap_context_causal_100 (REAL-TSE Google Drive release; code REAL-TSE/wesep-real-tse @ d9ed77d)
- Params: 27242122 (measured)  Disk: 278.27 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 9.317 |
| Mode | offline |
| Audio (s, timing subset) | 22.49 |
| Processing (s, median of 3) | 43.881 |
| RTF | 1.951 |
| RTFx | 0.51 |
| Algorithmic latency | 32 ms (one 512-sample STFT window (causal BSRNN); not run as a stream here) |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 1874.5 |

## Not measured

- chunk_compute_ms: causal model run whole-file (no streaming loop in the repo's extractor)

## Notes

- 16 kHz BSRNN (win 512, hop 128), trained on clean LibriSpeech train-clean-100 mixtures (per config.yaml).
- Repo extractor defaults: no VAD on the enrollment, output peak-normalised to 0.9.
- Causal model run over the whole file in one call: same output as streaming, but per-chunk compute and real-time OK are not measured (VoxLock, row 31, is a streaming build on this baseline).
