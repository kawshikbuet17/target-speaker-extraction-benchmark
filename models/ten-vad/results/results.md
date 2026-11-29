# Results: TEN-VAD

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32 (native lib), CPU threads 1
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: ten-vad 1.0.6.10 (PyPI), native lib, hop 256 (16 ms)
- Params: 75516 (measured)  Disk: 0.31 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 0.0009 |
| Mode | streaming |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 2.977 |
| RTF | 0.015 |
| RTFx | 65.78 |
| Chunk (ms) | 16 |
| Lookahead (ms) | 0 |
| Algorithmic latency (ms) | 16 |
| Chunk compute mean/p50/p95/max (ms) | 0.227 / 0.205 / 0.383 / 1.366 |
| First-output latency (ms) | 16.54 |
| Real-time OK (p95 < chunk) | True |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 61 |

## Quality

| Metric | Value |
|---|---|
| speech_frames_synthetic.precision | 0.998 |
| speech_frames_synthetic.recall | 0.976 |
| speech_frames_synthetic.f1 | 0.987 |
| speech_frames_real.precision | 0.989 |
| speech_frames_real.recall | 0.824 |
| speech_frames_real.f1 | 0.899 |

## Not measured

- peak_gpu_mb: CPU-only library

## Notes

- Params counted from the official ONNX export (src/onnx_model/ten-vad.onnx); the pip wheel embeds the model in libten_vad.so.
- Segments come from TEN-VAD's own per-hop flags (threshold 0.5), then min speech 250 ms, min silence 100 ms, pad 30 ms.
- libten_vad.so needs libc++; setup.sh unpacks it into .venv/libcxx (no system install).
