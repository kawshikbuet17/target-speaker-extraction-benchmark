# Results: WeSep pretrained BSRNN + ECAPA (VoxCeleb1)

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32, CPU threads 1
- Test set: tsebench-v1 (1 items, manifest 0e02e295d6076576)
- Variants tested: bsrnn_ecapa_vox1.tar.gz (WeSep model hub; code wenet-e2e/wesep wesep_2024 @ 4c899c4)
- Params: 27617800 (measured)  Disk: 282.63 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 4.05 |
| Mode | offline |
| Audio (s, timing subset) | 22.49 |
| Processing (s, median of 3) | 55.463 |
| RTF | 2.466 |
| RTFx | 0.41 |
| Algorithmic latency | whole file (non-causal BSRNN) |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 1627.1 |

## Notes

- 16 kHz BSRNN, trained with online 2-speaker mixing on VoxCeleb1 (per config.yaml), ECAPA speaker encoder frozen.
- Repo extractor defaults: no VAD on the enrollment, output peak-normalised to 0.9.
- Non-causal: whole file in one call.
