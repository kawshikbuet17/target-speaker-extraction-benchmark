# Silero VAD v6

Small streaming voice activity detector. It finds speech from any speaker, not just the target.
Approach: VAD (the front-end of a "VAD + speaker verification" gate).
- Source: https://github.com/snakers4/silero-vad (PyPI `silero-vad` 6.3, released 2026-11-23)
- License: MIT (commercial use: yes)
- Params: 243,585 (measured, 16 kHz sub-model; the JIT file also has a 219,009-param 8 kHz sub-model)

## Requirements
CPU is enough (GPU optional). Python 3.10. About 2.3 MB of weights (shipped inside the pip package). The venv is ~5 GB because of torch.

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --output segments.json --output-wav speech_only.wav --device cuda
```
`run.py` feeds the audio in 32 ms chunks (streaming) and writes speech segments as JSON.
`--enroll` is accepted but ignored, because a VAD has no enrollment.

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/
python benchmark.py --testset ../../data --out results/cpu/ --outputs outputs_cpu/ --device cpu --threads 1
python ../../scripts/score.py --model-dir .
```

## Results
Test set `tsebench-v1` (24 synthetic + 10 Krisp files). Streaming, 512-sample chunks (32 ms), fp32.

| Metric | Tesla T4 (cuda) | Xeon E5-2650 v3 (cpu, 1 thread) |
|---|---|---|
| RTF (median of 3) | 0.031 | 0.019 |
| Algorithmic latency | 32 ms | 32 ms |
| Chunk compute mean / p50 / p95 / max | 1.00 / 0.98 / 1.43 / 3.23 ms | 0.63 / 0.62 / 1.09 / 2.55 ms |
| First-output latency | 33.1 ms | 32.7 ms |
| Real-time OK (p95 < 32 ms) | yes | yes |
| Load time | 0.44 s | – |
| Peak GPU memory | 152 MB (incl. CUDA context) | – |
| Peak RAM | 838 MB | 413 MB |

Quality (speech frames, any speaker, 10 ms):

| Set | Precision | Recall | F1 |
|---|---|---|---|
| synthetic | 0.997 | 0.979 | 0.988 |
| real (Krisp) | 0.990 | 0.775 | 0.869 |

## Notes
- The CPU run is faster than the GPU run. Each 32 ms chunk is tiny, so the CPU-to-GPU copy and kernel launch cost more than the math. Use CPU in production.
- `silero_vad` sets `torch.set_num_threads(1)` on import, so every run uses 1 CPU thread.
- Lower recall on Krisp is partly a label effect. Krisp segments are coarse spans that include short pauses, and the VAD correctly marks those pauses as silence.
- Segment post-processing uses silero's defaults: thresholds 0.5 / 0.35, min speech 250 ms, min silence 100 ms, pad 30 ms.
- Not tested: the ONNX model and the 8 kHz sub-model.
- WER is not reported: a VAD alone does not remove other speakers.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
