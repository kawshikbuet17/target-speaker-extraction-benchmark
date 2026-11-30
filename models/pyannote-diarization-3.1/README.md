# pyannote speaker-diarization-3.1 + enrollment pick

pyannote's previous standard pipeline: segmentation-3.0 (overlap-aware, 10 s windows), WeSpeaker ResNet34-LM embeddings, agglomerative clustering. WhisperX builds on it. For the target user, I keep the diarized speaker(s) whose pipeline centroid (`return_embeddings=True`) is closest to the enrollment embedding (same WeSpeaker model).
Approach: gate (offline 2nd pass).
- Source: https://huggingface.co/pyannote/speaker-diarization-3.1
- License: MIT. Gated: accept the conditions for this pipeline and for `pyannote/segmentation-3.0`, and use an HF token. WeSpeaker model CC-BY-4.0. Commercial use: yes
- Params: 8,107,601 (measured: segmentation-3.0 + WeSpeaker ResNet34-LM)

## Requirements
GPU (or CPU, slower). Python 3.10, pyannote.audio 3.3.2, `huggingface_hub<1.0`. Weights 33 MB (in `../../cache/pyannote`).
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
| RTF (median of 3) | 0.101 (RTFx 9.9) |
| Algorithmic latency | whole file (offline clustering) |
| Load time | 2.09 s |
| Peak GPU memory | 2,830 MB |
| Peak RAM | 1,574 MB |

| Quality | Raw | Best speaker | All speakers with cosine ≥ τ = 0.4095 |
|---|---|---|---|
| Target frames P / R / F1, synthetic | – | 0.893 / 0.868 / 0.880 | 0.878 / 0.939 / 0.907 |
| Target frames P / R / F1, Krisp | – | 0.990 / 0.914 / 0.950 | same |
| WER Krisp (corpus / median item) | 26.5% / 17.1% | **6.5% / 3.9%** | same |
| WER synthetic (corpus / median item) | 31.3% / 5.0% | 35.7% / 16.4% | **29.7% / 8.0%** |
| Leaked words / min (Krisp) | 42.0 | 0.8 | 0.8 |

τ is the EER point of the pipeline's WeSpeaker embedding on the clean LibriSpeech trials, fixed before the test.

## Notes
- It is among the best offline gates on both sets. On Krisp, its 3.9% median WER is the lowest so far. With τ, it is one of only three gates that lower synthetic WER (with sherpa-onnx and LS-EEND), because the segmentation model keeps overlapping speech.
- Speaker counts are 1–5 per file. It over-splits some synthetic mixtures, which the τ pick fixes.
- GPU memory is high for an 8M-param pipeline (2.8 GB peak), driven by batched sliding-window inference.
- Not tested: tuned clustering hyper-parameters, the `exclusive` output, and CPU timing.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
