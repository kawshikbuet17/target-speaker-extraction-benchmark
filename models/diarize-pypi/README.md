# diarize (PyPI) + enrollment pick

Lightweight CPU speaker diarization (Silero VAD, WeSpeaker ResNet34-LM ONNX embeddings, GMM-BIC speaker count, spectral clustering). For the target user, I pick the diarized speaker(s) closest to the enrollment.
Approach: gate (offline 2nd pass).
- Source: https://pypi.org/project/diarize/ (0.1.2), https://github.com/FoxNoseTech/diarize
- License: Apache-2.0 code; WeSpeaker model CC-BY-4.0 (commercial use: yes)
- Params: 6,873,921 (measured: WeSpeaker ONNX + Silero 16 kHz)

## Requirements
CPU only. Python 3.10. WeSpeaker ONNX 26.5 MB, downloaded to `../../cache/wespeaker` instead of `~/.wespeaker` (`diarize_lib.py` redirects it).

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output segments.json --output-wav gated.wav --device cpu
```

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/          # pick: best single cluster
python pick_threshold.py --testset ../../data                    # variant: all clusters with cosine >= tau
python ../../scripts/score.py --model-dir .
python ../../scripts/score.py --model-dir . --outputs outputs_thr --results results/thr
```

## Results
Test set `tsebench-v1`. CPU: Xeon E5-2650 v3 (diarize's embedding runs with 1 ONNX thread). Offline, whole file.

| Metric | Value |
|---|---|
| RTF (median of 3) | 0.248 (RTFx 4.0) |
| Algorithmic latency | whole file (offline clustering) |
| Load time | 0.10 s |
| Peak RAM | 785 MB |

| Quality | Raw | Best single cluster | All clusters with cosine ≥ τ = 0.41 |
|---|---|---|---|
| Target frames P / R / F1, synthetic | – | 0.895 / 0.184 / 0.305 | 0.908 / 0.578 / 0.707 |
| Target frames P / R / F1, Krisp | – | 0.984 / 0.524 / 0.684 | 0.978 / 0.932 / 0.955 |
| WER Krisp (corpus / median item) | 26.5% / 17.1% | 48.1% / 66.3% | **7.8% / 5.0%** |
| WER synthetic (corpus / median item) | 31.3% / 5.0% | 83.0% / 81.4% | 43.5% / 40.5% |
| Leaked words / min (Krisp) | 42.0 | 3.4 | 1.3 |

τ is the EER point of the same WeSpeaker model on the clean LibriSpeech trials. It is fixed without looking at the test mixtures.

## Notes
- Auto speaker counting over-splits a lot on this data. It finds 7–11 "speakers" in the 2–3 speaker synthetic mixtures and 1–19 in the Krisp files. Keeping only the single best cluster therefore drops most of the target.
- Keeping all clusters above τ fixes that. It gives the best calibrated Krisp result so far (7.8% WER, 1.3 leaked words per minute).
- On equal-level overlapping speech (synthetic), it has the same limit as every gate: one label per time, so overlap is lost or leaked.
- `diarize` writes a temp wav for every embedding window, which adds I/O time.
- Not tested: passing `num_speakers` or `max_speakers` (unknown in production), and GPU (the package is CPU-only).

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
