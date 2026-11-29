# Ultra-Sortformer 8spk + enrollment prefeed

A community fine-tune of Streaming Sortformer v2.1, widened from 4 to 8 speaker slots and fine-tuned on synthetic Korean multi-speaker sessions (per the xlsx). Same gate as rows 36–38.
Approach: gate (streaming).

```
[enroll.wav][0.3 s silence][ live mixture ... ] -> streaming Sortformer (8 slots) -> speaker channels
target = channel most active during the enrollment (expected: channel 0); gate = its activity (threshold 0.5)
```

- Source: https://huggingface.co/mago-ai/ultra_diar_streaming_sortformer_8spk_v1 (rev `08c94f3`), code https://github.com/LilDevsy0117/Ultra-Sortformer
- License: Apache-2.0 on the fine-tuned weights. The base model is under the NVIDIA Open Model License, and the card says it "may be subject to separate terms". Commercial use: unclear.
- Params: 117,696,272 (measured)

## Requirements
GPU (or CPU, slower). Python 3.12, NeMo Speech from GitHub (commit `085f576`; same env as `../nemotron3-diarization`), torch 2.8.0. Checkpoint 471 MB (`.nemo`).

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output segments.json --output-wav gated.wav --config low --device cuda
```
`--config`: `low` (1.04 s, default), `ultra_low` (0.32 s), `offline`. These are v2.1 settings.

## Benchmark
```bash
python benchmark.py --testset ../../data --config low --out results/
python ../../scripts/score.py --model-dir .
```

## Results
Test set `tsebench-v1`. Tesla T4, fp32, `low` config (1.04 s). Raw mixture: WER 31.3% synthetic (median item 5.0%), 26.5% Krisp (median 17.1%), 42.0 leaked words/min.

| Metric | Ultra-Sortformer 8spk | Base v2.1 (row 37) |
|---|---|---|
| Target F1 synthetic / Krisp | 0.942 / 0.873 | 0.961 / 0.940 |
| WER synthetic (median item) | 10.9% (3.8%) | **7.3%** (4.7%) |
| WER Krisp (median item) | 24.3% (4.6%) | 10.1% (4.1%) |
| Leaked words / min (Krisp) | 0.8 | 0.8 |
| Channel-0 drift (enrollment channel) | 0 / 34 | 1 / 34 |

| Speed (T4, throttled) | Value |
|---|---|
| Chunk / algorithmic latency | 480 ms / 1.04 s |
| Chunk compute mean / p95 | 176 / 255 ms (real-time OK) |
| First-output latency | 1.15 s |
| RTF (includes the enrollment prefeed) | 0.402 |
| SM clock median (max) / max temp / time throttled | 300 (1,590) MHz / 89 °C / 93% |

Load time 14.0 s. Peak GPU memory 1,346 MB. Peak RAM 2.1 GB.

## Notes
- Good on synthetic overlap (10.9%, better than Audar and G-STAR) but bad on Krisp (24.3%). Two call-center files go to about 83% WER: krisp_call_center_103 and krisp_call_center_089.
- In both files the user's channel goes silent after about 30 s (last active at 33.0 s and 31.2 s; v2.1 keeps the user to 70.4 s and 50.4 s). The user's speech moves to another slot mid-session. The drift metric only checks the enrollment channel, so it doesn't catch this. Audar shows the same failure on one file.
- The card warns that the 8-speaker head changes behavior on short or few-speaker sessions. This test (2–3 speakers) is exactly that case.
- The speed is the same as v2.1 (same encoder). The T4 was throttled (see the parent README).
- Not tested: ultra_low and offline configs, Korean audio, and 5+ speaker audio.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
