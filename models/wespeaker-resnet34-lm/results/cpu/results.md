# Results: WeSpeaker ResNet34-LM (pyannote)

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32, CPU threads 1
- Test set: tsebench-v1 (40 items, manifest 0e02e295d6076576)
- Variants tested: pyannote/wespeaker-voxceleb-resnet34-LM via pyannote.audio 4.1.1
- Params: 6634336 (measured)  Disk: 26.65 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.486 |
| Mode | offline |
| Audio (s, timing subset) | 211.96 |
| Processing (s, median of 3) | 16.417 |
| RTF | 0.077 |
| RTFx | 12.91 |
| Algorithmic latency | segment length, 3-8 s here |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 1266.7 |

## Not measured

- quality: timing-only run (--no-quality); quality is in the GPU run

## Notes

- Embedding dim 256. Cosine scoring, no score normalization.
