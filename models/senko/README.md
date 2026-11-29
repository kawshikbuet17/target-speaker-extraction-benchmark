# Senko + enrollment pick

Very fast speaker diarization: a heavily optimized version of the 3D-Speaker pipeline, with pyannote segmentation-3.0 as VAD, CAM++ (zh-en "advanced") embeddings, and spectral clustering on the GPU (RAPIDS). For the target user, I keep the speaker(s) whose Senko centroid is closest to the enrollment's Senko centroid.
Approach: gate (offline 2nd pass).
- Source: https://github.com/narcotic-sh/senko (commit `1bcb090`, installed with `[nvidia]`)
- License: MIT. The bundled models are segmentation-3.0 (MIT; Senko ships its own copy, no HF token needed) and CAM++ (Apache-2.0). Commercial use: yes
- Params: 8,404,357 (measured: segmentation-3.0 + CAM++ checkpoints)

## Requirements
NVIDIA GPU with compute capability ≥ 7.5 for `[nvidia]` (T4 is 7.5), a CUDA 12 driver, gcc + cmake (C++ fbank extractor), Python 3.11.
**The venv is about 11 GB** (torch 2.8 cu129 + RAPIDS cuML/cuDF). Models 34 MB (inside the repo clone).

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output segments.json --output-wav gated.wav --device cuda
python run.py --input mix.wav --enroll enroll.wav --output segments.json --tau 0.6169    # all speakers >= tau
```

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/      # writes outputs/ (best) and outputs_thr/ (tau)
python ../../scripts/score.py --model-dir .
python ../../scripts/score.py --model-dir . --outputs outputs_thr --results results/thr
```

## Results
Test set `tsebench-v1`. Tesla T4, fp32, GPU clustering. Offline, whole file.

| Metric | Value |
|---|---|
| RTF (median of 3) | 0.0109 (RTFx 91) |
| Algorithmic latency | whole file (offline clustering) |
| Load time | 58 s (warm-up of CAM++ and RAPIDS; the first ever load took 160 s) |
| Peak GPU memory | 988 MB |
| Peak RAM | 2,573 MB |

| Quality | Raw | Best speaker | All speakers with cosine ≥ τ = 0.6169 |
|---|---|---|---|
| Target frames P / R / F1, synthetic | – | 0.865 / 0.751 / 0.804 | 0.858 / 0.855 / 0.856 |
| Target frames P / R / F1, Krisp | – | 0.970 / 0.919 / 0.944 | 0.804 / 0.919 / 0.857 |
| WER Krisp (corpus / median item) | 26.5% / 17.1% | **6.2% / 4.6%** | 12.7% / 6.6% |
| WER synthetic (corpus / median item) | 31.3% / 5.0% | 54.1% / 50.0% | 45.0% / 13.4% |
| Leaked words / min (Krisp) | 42.0 | 1.0 | 15.0 |

τ is the EER point of Senko centroids on the clean LibriSpeech trials, fixed before the test.

## Notes
- It is the fastest diarizer here (RTF 0.011, about 2 s for 196 s of audio), fast enough to re-diarize a growing buffer every few seconds. The catch is the long warm-up at load.
- On Krisp, the best-speaker pick matches the best gates (6.2% WER). The τ variant lets the background talker in: centroids of a short enrollment clip are less sharp, and τ calibrated on clean pairs is too loose here.
- On synthetic equal-level mixtures, the single-label output loses target words in overlaps (the README says there is no overlap handling yet). The best-speaker pick also misses parts the clustering gave to a second cluster.
- Speaker counts found: 1–5 per file (mostly 2).
- Not tested: CPU mode (Silero VAD + CPU clustering), `mer_cos` tuning, and `accurate=False`.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
