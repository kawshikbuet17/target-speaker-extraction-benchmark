# pyannote segmentation-3.0

Local speaker segmentation model: speech activity plus up to 3 speakers per 10 s window (powerset output). It is the building block inside diart, sherpa-onnx, Senko and the pyannote pipelines.
Approach: gate component. Here it is scored as a **VAD** (official `VoiceActivityDetection` pipeline). Target gating built on it is measured in diart, the pyannote 3.1 / community-1 pipelines, sherpa-onnx and Senko (see those rows).
- Source: https://huggingface.co/pyannote/segmentation-3.0
- License: MIT. Gated: accept the conditions on Hugging Face and use an HF token (commercial use: yes)
- Params: 1,473,265 (measured)

## Requirements
GPU or CPU. Python 3.10. Weights 5.9 MB. pyannote.audio 3.3.2 needs `huggingface_hub<1.0`, because newer versions removed `use_auth_token`.
```bash
export HF_TOKEN=<your read token>     # after accepting the model conditions on HF
```

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --output segments.json --output-wav speech_only.wav --device cuda
```

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/
python ../../scripts/score.py --model-dir .
```

## Results
Test set `tsebench-v1` (24 synthetic + 10 Krisp files). Tesla T4, fp32.

| Metric | Value |
|---|---|
| RTF (median of 3) | 0.0026 (RTFx 378) |
| Algorithmic latency | 10 s (segmentation window; offline, 1 s step) |
| Load time | 0.99 s |
| Peak GPU memory | 1,292 MB |
| Peak RAM | 1,169 MB |

Quality (speech frames, any speaker, 10 ms):

| Set | Precision | Recall | F1 |
|---|---|---|---|
| synthetic | 0.989 | 0.982 | 0.986 |
| real (Krisp) | 0.992 | 0.798 | 0.885 |

## Notes
- As a VAD it is level with Silero, TEN-VAD and FireRedVAD (F1 0.985–0.988 synthetic, 0.87–0.90 Krisp), but it needs a 10 s context. Its value is the per-speaker and overlap output, which the pipelines built on it use.
- It was first documented as blocked (no HF access). It was benchmarked once the token and conditions were in place.
- Not tested: its streaming use inside diart (see the diart row), the overlap-detection output on its own, and CPU timing.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
