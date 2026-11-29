# WeSpeaker SimAM-ResNet34 / ResNet100 (VoxBlink2)

WeSpeaker speaker embeddings with SimAM attention, pretrained on VoxBlink2 (large, multilingual) and fine-tuned on VoxCeleb2. Tested as the official ONNX exports with ONNX Runtime; 256-dim embeddings.
Approach: speaker embedding. Variants: `r34` (main) and `r100`.
- Source: https://github.com/wenet-e2e/wespeaker (`docs/pretrained.md`). Files `voxblink2_samresnet34_ft.onnx` / `voxblink2_samresnet100_ft.onnx` from the WeSpeaker ModelScope mirror (wenet.org.cn did not respond)
- License: Apache-2.0 (WeSpeaker). Trained on VoxBlink2, so check its data terms (commercial use: unclear)
- Params (measured from the ONNX graphs): R34 25,205,762 · R100 50,212,224

## Requirements
GPU or CPU. Python 3.11: onnxruntime-gpu 1.26 has no cp310 wheels, and 1.20 is gone from PyPI. torch 2.5.1 is only used for the fbank front-end and the CUDA libs. Models: 101 MB (R34), 201 MB (R100).

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input segment.wav --enroll enroll.wav --output emb.npy --variant r34 --device cuda
```

## Benchmark
```bash
python benchmark.py --testset ../../data --variant r34 --out results/
python benchmark.py --testset ../../data --variant r100 --out results/r100/ --outputs outputs_r100/
python benchmark.py --testset ../../data --variant r34 --device cpu --threads 1 --no-quality --limit 40 --out results/r34_cpu/ --outputs outputs_r34_cpu/
python ../../scripts/score.py --model-dir .
python ../../scripts/score.py --model-dir . --outputs outputs_r100 --results results/r100
```

## Results
Test set `tsebench-v1`. GPU: Tesla T4 (ONNX Runtime CUDA EP, fp32). CPU: Xeon E5-2650 v3, 1 thread, 40 utterances.

| Variant | Params | EER clean | EER hard | minDCF hard | RTF T4 | RTF CPU 1 thread | Peak GPU mem | Peak RAM (GPU run) |
|---|---|---|---|---|---|---|---|---|
| SimAM-ResNet34 | 25.2M | 0.01% | 6.1% | 0.29 | 0.0195 | 0.247 | 636 MB | 1,024 MB |
| SimAM-ResNet100 | 50.2M | 0.00% | 10.2% | 0.35 | 0.0796 | 0.767 | 636 MB | 1,089 MB |

- Algorithmic latency: the segment length (one embedding per segment; 3–8 s here).

## Notes
- Both are near-perfect on the clean trials. On the hard (noisy, overlapped) trials, R34 is level with CAM++ / WeSpeaker R34-LM (6.1%), and R100 is worse (10.2%). The bigger model does not help here, and it is 3–4× slower.
- The GPU path is slow for its size (RTF 0.02–0.08). ONNX Runtime inserts 49 memcpy nodes on the CUDA EP. The PyTorch models would likely be faster.
- Peak GPU memory is identical for both (636 MB). That is likely ONNX Runtime's memory arena, not a true per-model figure.
- Not tested: the pretrain-only (non-`_ft`) models, the PyTorch checkpoints, and the w2v-BERT 2.0 MFA model (2.2 GB).

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
