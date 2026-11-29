# ECAPA2

ECAPA2 speaker embedding (192-dim): a hybrid 1D/2D-conv network from Ghent University, shipped as one TorchScript file. In this pipeline it checks that a speech segment is the enrolled user.
Approach: speaker embedding.
- Source: https://huggingface.co/Jenthe/ECAPA2 (`ecapa2.pt`)
- License: CC-BY-NC-4.0 (commercial use: no)
- Params: 27,107,708 (measured)

## Requirements
GPU or CPU. Python 3.10, torch 2.5.1. Checkpoint 109 MB (TorchScript, no model code needed).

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
python ../../scripts/score.py --model-dir .
```

## Results
Test set `tsebench-v1`. Tesla T4, fp32, TorchScript with the JIT optimizer off (as the model card advises).

| Metric | Value |
|---|---|
| EER clean (12,720 trials) | **0.05%** (minDCF 0.017) |
| EER hard (792 trials, 49 target) | 10.2% (minDCF 0.358) |
| RTF T4 | 0.297 (RTFx 3.4) |
| RTF CPU, 1 thread | not measured (did not finish; see Notes) |
| Algorithmic latency | segment length (one embedding per segment; 3–8 s here) |
| Load time | 1.24 s |
| Peak GPU memory | 2,098 MB |
| Peak RAM | 1,150 MB (GPU run) |

## Notes
- Clean EER is near perfect (0.05%; ReDimNet2+ gets 0.00%). On the hard set it is the second weakest (10.2%; TitaNet-L 2.3%, SpeechBrain ECAPA 12.1%). Noisy, overlapped crops hurt it more than most.
- It is very slow for its size. On the T4 the RTF is 0.30, about 100× slower than TitaNet-L (0.003). Repeated probes gave the same steady-state RTF (0.296) with the JIT optimizer on or off and with the profiling executor off. The first pass right after start was faster (RTF 0.09–0.12), and that did not repeat. Cause not verified.
- CPU timing failed. A 1-thread run over 40 utterances (about 200 s of audio, 1 warm-up + 3 passes) was still going after 4.5 h and was stopped. A second probe (1 warm-up + 5 utterances, about 30 s of audio, 1 thread) did not finish within its 50-minute limit. This TorchScript model is far too slow on this CPU for the test (RTF not measured. The 4.5 h without finishing under 800 s of audio implies an RTF above about 20).
- Not usable in a product: the weights are CC-BY-NC-4.0.
- Not tested: the model card's optional half-precision mode and frame-level features.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
