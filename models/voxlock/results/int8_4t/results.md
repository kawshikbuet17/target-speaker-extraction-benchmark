# Results: VoxLock (int8)

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision int8 (ONNX Runtime), CPU threads 4
- Test set: tsebench-v1 (1 items, manifest 0e02e295d6076576)
- Variants tested: voxlock 1.3.1, onnx/v2 int8 (HF arbazsiddiqui/voxlock @ 2413b29)
- Params: 24506289 (measured)  Disk: 77.58 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.162 |
| Mode | streaming |
| Audio (s, timing subset) | 22.49 |
| Processing (s, median of 3) | 18.233 |
| RTF | 0.811 |
| RTFx | 1.23 |
| Chunk (ms) | 40 |
| Lookahead (ms) | 24 |
| Algorithmic latency (ms) | 64 |
| Chunk compute mean/p50/p95/max (ms) | 32.527 / 31.323 / 38.867 / 84.21 |
| First-output latency (ms) | 130.43 |
| Real-time OK (p95 < chunk) | True |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 226.4 |

## Not measured

- peak_gpu_mb: CPU-only package

## Notes

- Voice sample = the test set's enrollment clip (VoxLock uses its loudest 3 s); vl.stream(sample) then push().
- Algorithmic latency = 40 ms chunk + 24 ms model delay (STFT window - hop, per the authors).
- first_output = wall time from stream start (incl. voice-sample encoding) to the first non-empty push output.
- Params = initializer elements of the enroll + chunk ONNX graphs (int8 weights counted as elements).
