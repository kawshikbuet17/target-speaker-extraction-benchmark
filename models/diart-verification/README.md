# diart + enrollment prefeed

Streaming speaker diarization (diart): pyannote segmentation-3.0 on rolling 5 s windows, WeSpeaker ResNet34-LM embeddings, and incremental clustering. For the target user, the enrollment clip is fed first. The diart speaker created for it is the target, and its live activity is the gate.
Approach: gate (streaming). The xlsx row says "diart + speaker verification". Here the verification is done by diart's own incremental clustering against the prefed enrollment.
- Source: https://github.com/juanmc2005/diart (PyPI `diart` 0.9.2)
- License: MIT (diart). segmentation-3.0 is MIT but gated (HF conditions + token). WeSpeaker ResNet34-LM is CC-BY-4.0. Commercial use: yes
- Params: 8,107,601 (measured: segmentation-3.0 + WeSpeaker ResNet34-LM)

## Requirements
GPU or CPU. Python 3.10. Needs NumPy < 2, pyannote.audio 3.3.2 and `huggingface_hub<1.0`. Weights 33 MB (in `../../cache/pyannote`).
```bash
export HF_TOKEN=<your read token>     # after accepting https://huggingface.co/pyannote/segmentation-3.0
```

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output segments.json --output-wav gated.wav --device cuda
```

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/
python ../../scripts/score.py --model-dir .
```

## Results
Test set `tsebench-v1`. Tesla T4, fp32. 5 s window, 0.5 s step, latency 0.5 s.

| Metric | Value |
|---|---|
| RTF (median of 3, includes prefeed) | 0.281 |
| Algorithmic latency | 500 ms (diart latency = step) |
| Step compute mean / p50 / p95 / max | 117 / 169 / 172 / 180 ms per 0.5 s step |
| First-output latency | 660 ms |
| Real-time OK (p95 < 500 ms) | yes |
| Load time | 1.77 s |
| Peak GPU memory | 264 MB |
| Peak RAM | 1,318 MB |

| Quality | Raw | diart gate |
|---|---|---|
| Target frames P / R / F1, synthetic | – | 0.827 / 0.767 / 0.796 |
| Target frames P / R / F1, Krisp | – | 0.960 / 0.900 / 0.929 |
| WER Krisp (corpus / median item) | 26.5% / 17.1% | 11.4% / 6.2% |
| WER synthetic (corpus / median item) | 31.3% / 5.0% | 42.2% / 39.6% |
| Leaked words / min (Krisp) | 42.0 | 3.1 |
| Target not on speaker0 (drift) | – | 1 of 34 files |

## Notes
- It is a true streaming gate with 0.5 s latency, half that of LS-EEND, but less accurate. LS-EEND gets 18.2% synthetic and 8.3% Krisp WER at 1.07 s latency.
- Step compute is bimodal (mean 117 ms, p50 169 ms) because some steps skip the embedding for silent windows.
- With only 0.5 s latency, each output frame sees little future context, which hurts in overlapped speech (synthetic).
- diart's maintenance has slowed (NumPy < 2, pyannote 3.x). It still installs fine with the pins above.
- Not tested: higher latency (up to 5 s, which the diart paper reports as more accurate), tuning tau / rho / delta, and other embeddings.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
