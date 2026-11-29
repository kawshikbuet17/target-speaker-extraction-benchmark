# FireRedVAD

DFSMN-based voice activity detector from Xiaohongshu (FireRedASR2S). It comes as a streaming model (Stream-VAD) and an offline model (VAD).
It finds speech from any speaker. Approach: VAD.
- Source: https://github.com/FireRedTeam/FireRedVAD, weights: https://huggingface.co/FireRedTeam/FireRedVAD (PyPI `fireredvad` 0.0.2)
- License: Apache-2.0 (commercial use: yes)
- Params: 567,937 (Stream-VAD), 588,417 (offline VAD), measured

## Requirements
CPU or GPU. Python 3.10. Weights 2.3 MB per model (downloaded to `../../cache/hf`). 16 kHz input only.

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --output segments.json --mode stream --device cuda    # real-time model
python run.py --input mix.wav --output segments.json --mode offline --device cuda   # offline model
```

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/                                   # Stream-VAD, cuda
python benchmark.py --testset ../../data --out results/cpu/ --outputs outputs_cpu/ --device cpu --threads 1
python benchmark.py --testset ../../data --out results/offline/ --outputs outputs_offline/ --mode offline
python ../../scripts/score.py --model-dir .
python ../../scripts/score.py --model-dir . --outputs outputs_offline --results results/offline
```

## Results
Test set `tsebench-v1` (24 synthetic + 10 Krisp files). fp32. Main result = Stream-VAD on a Tesla T4.

| Metric | Stream-VAD, T4 | Stream-VAD, CPU 1 thread | Offline VAD, T4 |
|---|---|---|---|
| RTF (median of 3) | 0.531 | 0.575 | 0.0034 |
| Algorithmic latency | 25 ms (25 ms window, 10 ms hop) | 25 ms | 1.625 s (1.6 s model lookahead + 25 ms window) |
| Per-hop compute mean / p50 / p95 / max | 5.39 / 5.13 / 7.36 / 12.7 ms | 5.73 / 5.49 / 8.90 / 14.9 ms | – |
| First-output latency | 30.0 ms | 29.1 ms | – |
| Real-time OK (p95 < 10 ms) | yes | yes | – |
| Load time | 0.66 s | 0.41 s | 0.69 s |
| Peak GPU memory | 152 MB | – | 284 MB |
| Peak RAM | 644 MB | 429 MB | 666 MB |

Quality (speech frames, any speaker, 10 ms):

| Set | Stream-VAD P / R / F1 | Offline VAD P / R / F1 |
|---|---|---|
| synthetic | 0.992 / 0.983 / 0.988 | 0.992 / 0.985 / 0.988 |
| real (Krisp) | 0.990 / 0.781 / 0.873 | 0.991 / 0.783 / 0.875 |

## Notes
- Accuracy is the same as Silero and TEN-VAD on this data. Compute is much higher: about 5 ms per 10 ms hop, against 0.2 ms for TEN-VAD and 0.6 ms per 32 ms for Silero on CPU. Most of that time is the Python feature extraction (kaldi-native-fbank) and the Python-side per-frame call. It still passes real-time on p95, but max hop times reach 12–15 ms.
- Streaming is real frame-by-frame: one `detect_frame()` per 10 ms on the latest 25 ms window. The Stream-VAD model has no lookahead (N2 = 0). The 5-frame causal smoothing adds a little decision delay on top.
- The offline VAD looks ahead 20 frames in each of 8 layers (1.6 s), so it is not real-time.
- Thresholds come from the official README examples (speech threshold 0.4).
- Not tested: the AED (audio event) model and the NCNN runtime.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
