# TEN-VAD

Very small streaming voice activity detector from Agora. It is a native C library with Python bindings.
It finds speech from any speaker. Approach: VAD.
- Source: https://github.com/TEN-framework/ten-vad (PyPI `ten-vad` 1.0.6.10)
- License: Apache-2.0 plus Agora's extra conditions. You may not deploy it in a way that competes with Agora's offerings (commercial use: unclear, read the LICENSE before production)
- Params: 75,516 (measured on the official ONNX export; the pip wheel has the model built into `libten_vad.so`)

## Requirements
CPU only (Linux x64). Python 3.10. Disk: 0.31 MB library. `libc++` is needed: `setup.sh` unpacks it into `.venv/libcxx` with `apt-get download` + `dpkg -x`, so no system install happens.

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --output segments.json --output-wav speech_only.wav --device cpu
```
Streams 256-sample hops (16 ms). Use `--hop 160` for 10 ms hops. `--device cuda` falls back to CPU.

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/ --device cpu
python ../../scripts/score.py --model-dir .
```

## Results
Test set `tsebench-v1` (24 synthetic + 10 Krisp files). CPU: Xeon E5-2650 v3, 1 thread. Hop 256 (16 ms).

| Metric | Value |
|---|---|
| RTF (median of 3) | 0.0152 (RTFx 66) |
| Algorithmic latency | 16 ms (hop; no lookahead documented) |
| Per-hop compute mean / p50 / p95 / max | 0.23 / 0.21 / 0.38 / 1.37 ms |
| First-output latency | 16.5 ms |
| Real-time OK (p95 < 16 ms) | yes |
| Peak RAM | 61 MB |
| Peak GPU memory | n/a (CPU only) |

Quality (speech frames, any speaker, 10 ms):

| Set | Precision | Recall | F1 |
|---|---|---|---|
| synthetic | 0.998 | 0.976 | 0.987 |
| real (Krisp) | 0.989 | 0.824 | 0.899 |

## Notes
- Compared with Silero VAD (row 01) on the same data: about the same F1 on synthetic, higher recall on Krisp (0.899 vs 0.869 F1), half the latency (16 vs 32 ms), and roughly a third of the compute per hop.
- RTF includes Python-side audio loading and int16 conversion. Per-hop compute is the native call only.
- Segments come from TEN-VAD's own flags (threshold 0.5), with the same post-processing as Silero: min speech 250 ms, min silence 100 ms, pad 30 ms.
- Not tested: the 10 ms hop, and the separate ONNX build path from the repo.
- Check the non-compete clause before using it in a product.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
