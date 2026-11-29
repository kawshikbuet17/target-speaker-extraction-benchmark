# Streaming Sortformer 4spk v2.1 + enrollment prefeed

NVIDIA's streaming Sortformer diarizer (up to 4 speakers, 80 ms output frames). Same idea as row 36: feed the enrollment first, so the user should land on output channel 0, then use that channel as the gate.
Approach: gate (streaming).

```
[enroll.wav][0.3 s silence][ live mixture ... ] -> streaming Sortformer -> 4 speaker channels
target = channel most active during the enrollment (expected: channel 0); gate = its activity (threshold 0.5)
```

- Source: https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1 (`.nemo`, rev `cd03eee`)
- License: NVIDIA Open Model License (commercial use: yes)
- Params: 117,693,960 (measured)

## Requirements
GPU (or CPU, slower). Python 3.12, NeMo Speech from GitHub (commit `085f576`; same env as `../nemotron3-diarization`), torch 2.8.0. Checkpoint 471 MB.

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output segments.json --output-wav gated.wav --config low --device cuda
```
`--config`: `low` (1.04 s, default), `ultra_low` (0.32 s), `offline` (30.4 s). These are the model card's settings.

## Benchmark
```bash
python benchmark.py --testset ../../data --config low --out results/
python benchmark.py --testset ../../data --config ultra_low --out results/ultra_low/ --outputs outputs_ultra_low/
python ../../scripts/score.py --model-dir .
python ../../scripts/score.py --model-dir . --outputs outputs_ultra_low --results results/ultra_low
```

## Results
Test set `tsebench-v1`. Tesla T4, fp32. Raw mixture: WER 31.3% synthetic (median item 5.0%), 26.5% Krisp (median 17.1%), 42.0 leaked words/min.

| Config | Algorithmic latency | Target F1 syn / Krisp | WER synthetic (median) | WER Krisp (median) | Leaked words/min | Channel-0 drift |
|---|---|---|---|---|---|---|
| low (main) | 1.04 s | 0.961 / 0.940 | **7.3%** (4.7%) | 10.1% (4.1%) | 0.8 | 1 / 34 |
| ultra_low | 0.32 s | 0.947 / 0.933 | 12.1% (6.2%) | 10.6% (4.6%) | 0.8 | 1 / 34 |

| Speed (T4, throttled) | low | ultra_low |
|---|---|---|
| Chunk | 480 ms | 240 ms |
| Chunk compute mean / p95 | 176 / 255 ms | 172 / 254 ms |
| Real-time OK (p95 < chunk) | yes | **no** |
| First-output latency | 1.14 s | 0.40 s |
| RTF (includes the enrollment prefeed) | 0.401 | 0.779 |
| SM clock median (max) / max temp / time throttled | 300 (1,590) MHz / 89 °C / 84% | 300 (1,305) MHz / 90 °C / 99% |

Load time 14.0 s. Peak GPU memory 1,346 MB. Peak RAM 2.2 GB.

## Notes
- Best synthetic WER of any model so far (7.3% at 1.04 s), ahead of Nemotron 3 (10.7%). On Krisp it is clearly worse than Nemotron 3 (10.1% vs 5.6%). Most of the Krisp gap comes from one file: krisp_work_211 goes to 66.7% WER.
- Drift: in krisp_work_240 the user's enrollment landed on channel 1, not 0. Picking the channel that was active during the enrollment (not blindly channel 0) still gave a good result there (WER 37.5% → 4.2%). So check the channel, don't assume it.
- The T4 ran at 300 MHz most of the time and reached 89–90 °C, above its 85 °C max operating temperature (see the parent README). The speed numbers are throttled.
- On pre-Ampere GPUs, `sortformer_lib.py` replaces NeMo's compiled FlexAttention with SDPA under the same mask (see row 36).
- Not tested: offline config, fp16, and long sessions (longest file 103 s).

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
