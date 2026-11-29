# WeSpeaker ResNet34-LM (pyannote)

WeSpeaker's ResNet34 speaker embedding (VoxCeleb, large-margin fine-tuned), wrapped for pyannote.audio. It is the default embedding of pyannote 3.1.
Approach: speaker embedding.
- Source: https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM (revision `837717d`)
- License: CC-BY-4.0 (commercial use: yes, with attribution). The model is not gated, so no HF token is needed.
- Params: 6,634,336 (measured)

## Requirements
GPU or CPU. Python 3.11. Weights 26.7 MB. Uses pyannote.audio 4.1.1 with torch 2.8.0 (CUDA 12.8 build). It works on driver 560. The default resolve pulled torch 2.15, which was not tried.

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input segment.wav --enroll enroll.wav --output emb.npy --device cuda
```

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/
python benchmark.py --testset ../../data --device cpu --threads 1 --no-quality --limit 40 --out results/cpu/ --outputs outputs_cpu/
python ../../scripts/score.py --model-dir .
```

## Results
Test set `tsebench-v1`. Tesla T4, fp32. RTF = extraction time per second of audio (median of 3).

| Metric | Value |
|---|---|
| EER clean (12,720 trials) | 0.37% (minDCF 0.013) |
| EER hard (792 trials, 49 target) | 6.2% (minDCF 0.20) |
| Algorithmic latency | segment length (one embedding per input segment; 3–8 s here) |
| RTF T4 | 0.0024 (RTFx 410) |
| RTF CPU, 1 thread (40 utterances) | 0.077 |
| Load time | 0.89 s |
| Peak GPU memory | 232 MB |
| Peak RAM | 1,443 MB (GPU run), 1,267 MB (CPU run) |

## Notes
- It is the fastest embedding on the GPU so far (RTF 0.0024). On the hard set it is level with CAM++ and ReDimNet2-B0 (6.1–6.2%), within the noise of 49 target trials.
- Embedding dim 256. Cosine scoring, no score normalization.
- pyannote.audio pulls many dependencies (lightning, torchcodec, ...): the venv here is 6.9 GB. For a light deployment, use WeSpeaker's own ONNX export.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
