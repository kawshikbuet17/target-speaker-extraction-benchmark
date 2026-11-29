# pyannote speaker-diarization-community-1 + enrollment pick

pyannote's current open pipeline (pyannote.audio 4.x): segmentation-3.0, WeSpeaker ResNet34-LM, improved clustering (VBx-style), plus an "exclusive" one-speaker-at-a-time output. For the target user, I keep the speaker(s) whose centroid (`DiarizeOutput.speaker_embeddings`) is closest to the enrollment embedding (same WeSpeaker model).
Approach: gate (offline 2nd pass).
- Source: https://huggingface.co/pyannote/speaker-diarization-community-1
- License: CC-BY-4.0. Gated: accept the conditions on HF and use an HF token. Commercial use: yes, with attribution
- Params: 8,107,601 (measured: segmentation-3.0 + WeSpeaker ResNet34-LM)

## Requirements
GPU (or CPU, slower). Python 3.11, pyannote.audio 4.1.1 with torch 2.8.0 (CUDA 12.8 build; works on driver 560). Weights 27 MB. The venv is 6.9 GB.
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
python run.py --input mix.wav --enroll enroll.wav --output segments.json --tau 0.4095     # all speakers >= tau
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
| RTF (median of 3) | 0.103 (RTFx 9.7) |
| Algorithmic latency | whole file (offline clustering) |
| Load time | 2.17 s |
| Peak GPU memory | 2,830 MB |
| Peak RAM | 1,766 MB |

| Quality | Raw | Best speaker | All speakers with cosine ≥ τ = 0.4095 |
|---|---|---|---|
| Target frames P / R / F1, synthetic | – | 0.790 / 0.914 / 0.847 | 0.762 / 0.979 / 0.857 |
| Target frames P / R / F1, Krisp | – | 0.982 / 0.913 / 0.946 | same |
| WER Krisp (corpus / median item) | 26.5% / 17.1% | 7.1% / 3.9% | same |
| WER synthetic (corpus / median item) | 31.3% / 5.0% | 37.5% / 35.0% | 32.3% / 25.4% |
| Leaked words / min (Krisp) | 42.0 | 1.8 | 1.8 |

## Notes
- On Krisp it is about as good as 3.1 (median WER 3.9% for both).
- On the synthetic set it is worse than 3.1. It finds at most 2 speakers (2 in 32 files, 1 in 2), even where there are 3, against 1–5 for 3.1. Interferer speech then often sits in the target's cluster, so the gate keeps it (precision 0.76–0.79).
- Often a speaker who talks mostly in overlap gets a NaN centroid, because pyannote excludes overlapped frames from embeddings. My pick then embeds that speaker's audio directly. A first run without this fallback skipped such speakers and muted 2 files completely. The numbers above are from the fixed run.
- Not tested: the exclusive output, oracle / min / max speaker counts, and CPU timing.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
