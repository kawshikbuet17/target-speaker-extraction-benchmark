# Nemotron 3 Diarization + enrollment prefeed

NVIDIA's streaming Sortformer-style diarizer (up to 8 speakers, 10 ms output frames). Sortformer numbers its output channels in order of first arrival. So if we feed the user's enrollment clip first, the user should land on channel 0, and that channel's activity is the gate.
Approach: gate (streaming).

```
[enroll.wav][0.3 s silence][ live mixture ... ]  -> streaming Sortformer (speaker cache + FIFO)
                                                       -> 8 channels of speaker activity
target = channel most active during the enrollment (expected: channel 0)
gate   = that channel's activity over the mixture (threshold 0.5)
```

- Source: https://huggingface.co/nvidia/Nemotron-3-Diarization (`Nemotron-3-Diarization.nemo`, rev `52a4326`)
- License: OpenMDW-1.1 (commercial use: yes)
- Params: 99,230,547 (measured)

## Requirements
GPU (or CPU, slower). Python 3.12. It needs **NeMo Speech from GitHub** (commit `085f576`, version 3.1.0). NeMo 3.0.0 on PyPI can't build the model's rope attention. torch 2.8.0. The venv is 7.4 GB. Checkpoint 199 MB.

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output segments.json --output-wav gated.wav --config low --device cuda
```
`--config`: `low` (1.04 s, default), `very_low` (0.64 s), `ultra_low` (0.32 s), `offline` (30.4 s). These are the model card's settings.

## Benchmark
```bash
python benchmark.py --testset ../../data --config low --out results/
python benchmark.py --testset ../../data --config ultra_low --out results/ultra_low/ --outputs outputs_ultra_low/
python benchmark.py --testset ../../data --config offline --out results/offline/ --outputs outputs_offline/
python ../../scripts/score.py --model-dir .
python ../../scripts/score.py --model-dir . --outputs outputs_ultra_low --results results/ultra_low
python ../../scripts/score.py --model-dir . --outputs outputs_offline --results results/offline
```

## Results
Test set `tsebench-v1`. Tesla T4, fp32. Raw mixture: WER 31.3% synthetic (median item 5.0%), 26.5% Krisp (median 17.1%), 42.0 leaked words/min.

| Config | Algorithmic latency | Target F1 syn / Krisp | WER synthetic (median) | WER Krisp (median) | Leaked words/min | Channel-0 drift |
|---|---|---|---|---|---|---|
| low (main) | 1.04 s | 0.971 / 0.949 | **10.7%** (3.3%) | **5.6%** (3.5%) | 0.8 | 0 / 34 |
| ultra_low | 0.32 s | 0.966 / 0.946 | **8.2%** (3.6%) | 7.1% (3.9%) | 1.3 | 0 / 34 |
| offline | 30.4 s | 0.969 / 0.949 | 9.8% (3.3%) | 5.9% (3.5%) | 0.8 | 0 / 34 |

| Speed (T4, throttled; see Notes) | low | ultra_low | offline |
|---|---|---|---|
| Chunk | 720 ms | 240 ms | 27.2 s |
| Chunk compute mean / p95 | 146 / 265 ms | 150 / 263 ms | 62 / 79 ms |
| Real-time OK (p95 < chunk) | yes | **no** | yes |
| First-output latency | 1.11 s | 0.39 s | 30.5 s |
| RTF (includes the enrollment prefeed) | 0.235 | 0.674 | 0.004 |

Load time 13.2 s. Peak GPU memory 816 MB. Peak RAM 2.1 GB.

## Notes
- This is the best gate so far on both test sets. Synthetic WER 10.7% at 1.04 s latency (the best before was USEF-TFGridNet at 11.3%, offline). Krisp WER 5.6% (DiariZen-Large offline: 5.7%). It also improves the synthetic *median* item (5.0% → 3.3%), as only DiariZen-Large with its τ pick does among the other gates (3.2%), so it keeps the target's speech during overlap instead of cutting it.
- The enrollment prefeed works: the enrolled user was on channel 0 in all 34 files, at all three latencies.
- Ultra-low (0.32 s) is even better on synthetic overlap (8.2%) and slightly worse on Krisp. On this T4 it is not real-time: each step costs about the same as a low-latency step but covers only 240 ms.
- **The T4 throttles itself.** It idles at about 82 °C (max operating 85 °C). Under load, the driver's thermal slowdown drops the SM clock from 1,590 MHz to 300 MHz within about 30 s. In a probe, the same 1.04 s step took 47 ms on a cool GPU and 229 ms once throttled. The speed numbers above are throttled numbers. A properly cooled T4 should be several times faster (not measured).
- On the T4, NeMo's torch.compile'd FlexAttention fails (its Triton kernel needs 80 KB of shared memory; the T4 has 64 KB). `sortformer_lib.py` swaps in PyTorch SDPA with the same mask on pre-Ampere GPUs. Outputs matched eager FlexAttention to within 2e-6, with no changed frame decisions on 4 test runs.
- Not tested: `very_low` (0.64 s), fp16, and long sessions (the longest file here is 103 s, so channel drift over an hour is not checked).

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
