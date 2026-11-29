# SUPlime + enrollment pick

Community pyannote 4.x diarization pipeline: a WavLM-Base+ segmentation model with a SimAM-ResNet34 embedding trained on VoxBlink2, and centroid agglomerative clustering. For the target user, I keep the speaker(s) whose pipeline centroid is closest to the enrollment embedding (same embedding model).
Approach: gate (offline 2nd pass).
- Source: https://huggingface.co/rewayai/suplime (rev `d2e7f59`), code: PyPI `suplime` 0.2.0
- License: **CC BY-NC 4.0 weights** (research-only training data; commercial use: no), MIT code. Gated: accept the conditions on HF and use an HF token
- Params: 139,536,967 (measured from the loaded pipeline: segmentation + embedding)

## Requirements
GPU with plenty of memory: **11.3 GB peak** on the T4. Python 3.11, pyannote.audio **4.0.7** (suplime 0.2.0 fails on 4.1.1: `Audio(mono=...)`), torch 2.8.0. Downloads 558 MB.
```bash
export HF_TOKEN=<your read token>
```

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output segments.json --output-wav gated.wav --device cuda
python run.py --input mix.wav --enroll enroll.wav --output segments.json --tau 0.4482     # all speakers >= tau
```

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/      # writes outputs/ (best) and outputs_thr/ (tau)
python ../../scripts/score.py --model-dir .
python ../../scripts/score.py --model-dir . --outputs outputs_thr --results results/thr
```

## Results
Test set `tsebench-v1`. Tesla T4, fp32. Offline, whole file.

| Metric | Value |
|---|---|
| RTF (median of 3) | 0.769 (RTFx 1.3) |
| Algorithmic latency | whole file (offline clustering) |
| Load time | 3.58 s |
| Peak GPU memory | 11,300 MB |
| Peak RAM | 2,929 MB |

| Quality | Raw | Best speaker | All speakers with cosine ≥ τ = 0.4482 |
|---|---|---|---|
| Target frames P / R / F1, synthetic | – | 0.743 / 0.981 / 0.845 | 0.732 / 0.989 / 0.841 |
| Target frames P / R / F1, Krisp | – | 0.984 / 0.937 / 0.960 | same |
| WER Krisp (corpus / median item) | 26.5% / 17.1% | 7.3% / 6.0% | same |
| WER synthetic (corpus / median item) | 31.3% / 5.0% | 29.6% / 19.1% | 28.2% / 12.4% |
| Leaked words / min (Krisp) | 42.0 | 0.8 | 0.8 |

## Notes
- On Krisp it is among the best (96% target-frame F1, 0.8 leaked words per minute). On synthetic it only slightly lowers corpus WER: it often merges the target and interferer (1 speaker in 12 of 34 files), so precision is low (0.74).
- It is about 7× slower and needs about 4× the GPU memory of pyannote 3.1 / community-1 (RTF 0.77 against 0.10; 11.3 GB against 2.8 GB), and is not better on this data.
- Non-commercial weights.
- Not tested: SUPlime-L (WavLM-Large, 349M) and CPU timing.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
