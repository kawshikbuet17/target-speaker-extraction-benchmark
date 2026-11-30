# WeSep toolkit (pretrained BSRNN + ECAPA)

WeSep is the WeNet community's target speaker extraction toolkit. Its main use is training your own TSE model, causal or not, with ONNX/JIT/C++ export. Its `wesep_2024` branch also ships one pretrained English model: a BSRNN separator conditioned on a frozen ECAPA-TDNN speaker embedding, trained with online 2-speaker mixing on VoxCeleb1. That model is benchmarked here.
Approach: extract (offline; the toolkit also has causal recipes).

- Source: https://github.com/wenet-e2e/WeSep (current `master` v0.1: training only, "pretrained models coming soon"); model from branch `wesep_2024` (commit `4c899c4`), `bsrnn_ecapa_vox1.tar.gz` from its model hub URL (ModelScope)
- License: Apache-2.0 (code). The weights' license is not stated. Commercial use: unclear.
- Params (measured): 27,617,800

## Requirements
GPU with a lot of memory for long files: **14.2 GB peak** on the T4 for files up to 103 s in one pass. CPU also works. Python 3.10, torch 2.5.1, wespeaker at commit `5807190` (needs `s3prl`, `whisper`, `peft` just to import). Download 262 MB.

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output target.wav --device cuda
```

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/
python benchmark.py --testset ../../data --device cpu --threads 1 --limit 1 --out results/cpu/ --outputs outputs_cpu/
python ../../scripts/score.py --model-dir .
```

## Results
Test set `tsebench-v1`. Tesla T4, fp32, whole file per call. Raw mixture: WER 31.3% synthetic (median item 5.0%), 26.5% Krisp (median 17.1%), 42.0 leaked words/min.

| Metric | Value |
|---|---|
| SI-SDRi (SIR 0 / 5 / 10 dB) | **10.7 dB** (11.0 / 11.1 / 10.2) |
| WER synthetic (corpus / median item) | **10.8%** / 3.0% |
| WER Krisp (corpus / median item) | 13.1% / 5.3% |
| Leaked words / min (Krisp) | 15.0 |
| RTF T4 (median of 3) | 0.054 (RTFx 18.6) |
| RTF CPU, 1 thread (1 file, 22.5 s) | 2.47 |
| Algorithmic latency | whole file (non-causal) |
| Load time | 4.7 s |
| Peak GPU memory / peak RAM | 14,236 MB / 1.4 GB |

The T4 was not thermally throttled during this run (max 84 °C, no thermal slowdown).

## Notes
- Best SI-SDRi of all extraction models (10.7 dB; REAL-TSE tfmap 8.8, TIGER 8.2, VoxLock 8.0) and the best synthetic WER among them (10.8%; USEF-TFGridNet 11.3%). On Krisp it is behind REAL-TSE tfmap (7.7%) and VoxLock (9.6%), and it leaks more background words (15 per minute).
- Offline and memory-hungry: one pass over a 103 s file nearly fills the T4. Real use needs windowing, or a causal model trained with the toolkit's recipes (as REAL-TSE and VoxLock did).
- The first attempt ran out of GPU memory while an unknown, non-benchmark process held 1.8 GB on the T4. The rerun watched the T4's process list every 5 s and saw only the benchmark.
- Not tested: training a causal model with the toolkit (out of scope), and windowed inference for long files.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
