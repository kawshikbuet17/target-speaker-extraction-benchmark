# TitaNet-Large

NVIDIA's TitaNet-Large speaker embedding (NeMo), 192-dim. It is NeMo-native, so it is easy to pair with Sortformer / Nemotron diarization.
Approach: speaker embedding.
- Source: https://huggingface.co/nvidia/speakerverification_en_titanet_large (rev `0dc382f`), NeMo 3.0.0
- License: CC-BY-4.0 (commercial use: yes)
- Params: 25,325,040 (measured)

## Requirements
GPU or CPU. Python 3.11, `nemo_toolkit[asr]` 3.0.0 with torch 2.8.0 (CUDA 12.8 build; works on driver 560). The venv is 7.4 GB. Checkpoint 203 MB (`.nemo` plus sample wavs in the HF repo).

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
Test set `tsebench-v1`. Tesla T4, fp32.

| Metric | Value |
|---|---|
| EER clean (12,720 trials) | 0.45% (minDCF 0.029) |
| EER hard (792 trials, 49 target) | **2.3%** (minDCF 0.143) |
| RTF T4 | 0.0030 (RTFx 329) |
| RTF CPU, 1 thread (40 utterances) | 0.073 |
| Algorithmic latency | segment length (one embedding per segment; 3–8 s here) |
| Load time | 1.44 s |
| Peak GPU memory | 506 MB |
| Peak RAM | 2,061 MB (GPU run), 1,774 MB (CPU run) |

## Notes
- It has the best hard-set EER of all embeddings tested: 2.3%, about 1 target trial wrong, against 6.1–12.2% for the others, and it ties the best minDCF (0.14). It handles noisy, overlapped crops well, and it is cheap (RTF 0.003 on the GPU, 0.07 on 1 CPU thread). It is the strongest candidate for a VAD + verification gate.
- NeMo forks about 30 worker processes when it restores the model. The first measurement counted their RSS and showed 14 GB of RAM. The memory monitor now counts the main process RSS plus the children's unique memory (USS), and the numbers above use that. Earlier rows do not spawn children, so their numbers are unchanged.
- Not tested: TitaNet-Small, score normalization, and swapping it into the VAD + verification gate (row 12 uses CAM++).

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
