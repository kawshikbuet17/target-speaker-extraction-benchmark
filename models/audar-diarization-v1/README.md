# Audar-Diarization-V1 + enrollment prefeed

Audar AI's fine-tune of Streaming Sortformer v2.1, widened from 4 to 8 speaker slots (80 ms output frames). Same gate as rows 36–37: feed the enrollment first, so the user should land on channel 0, then use that channel.
Approach: gate (streaming).

```
[enroll.wav][0.3 s silence][ live mixture ... ] -> streaming Sortformer (8 slots) -> speaker channels
target = channel most active during the enrollment (expected: channel 0); gate = its activity (threshold 0.5)
```

- Source: https://huggingface.co/audarai/Audar-Diarization-V1 (`config.yaml` + `model.safetensors`, rev `230e5af`)
- License: AudarAI Community License v1.0. Evaluation and benchmarking count as permitted Research Use (sections 1.13, 2.1, 9). Commercial use is allowed only for small "Community Entities" (fewer than 50 staff, under USD 2M revenue, and so on); bigger companies need an enterprise license. Commercial use for us: unclear.
- Params: 117,696,272 (measured; matches the card)

## Requirements
GPU (or CPU, slower). Python 3.12, NeMo Speech from GitHub (commit `085f576`; same env as `../nemotron3-diarization`), torch 2.8.0. Weights 471 MB (fp32 safetensors). `sortformer_lib.py` loads them the same way as the repo's `load_diarizer.py` (build the model from `config.yaml`, load the state dict strictly). The downloaded script itself is not run.

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output segments.json --output-wav gated.wav --config low --device cuda
```
`--config`: `low` (1.04 s, default; the card's latency), `ultra_low` (0.32 s), `offline`. These are v2.1 settings.

## Benchmark
```bash
python benchmark.py --testset ../../data --config low --out results/
python ../../scripts/score.py --model-dir .
```

## Results
Test set `tsebench-v1`. Tesla T4, fp32, `low` config (1.04 s). Raw mixture: WER 31.3% synthetic (median item 5.0%), 26.5% Krisp (median 17.1%), 42.0 leaked words/min.

| Metric | Audar-Diarization-V1 | Base v2.1 (row 37) |
|---|---|---|
| Target F1 synthetic / Krisp | 0.941 / 0.913 | 0.961 / 0.940 |
| WER synthetic (median item) | 17.6% (5.3%) | **7.3%** (4.7%) |
| WER Krisp (median item) | 15.3% (4.2%) | **10.1%** (4.1%) |
| Leaked words / min (Krisp) | 1.3 | 0.8 |
| Channel-0 drift (enrollment channel) | 0 / 34 | 1 / 34 |

| Speed (T4, throttled) | Value |
|---|---|
| Chunk / algorithmic latency | 480 ms / 1.04 s |
| Chunk compute mean / p95 | 176 / 255 ms (real-time OK) |
| First-output latency | 1.14 s |
| RTF (includes the enrollment prefeed) | 0.404 |
| SM clock median (max) / max temp / time throttled | 300 (1,590) MHz / 89 °C / 97% |

Load time 13.1 s. Peak GPU memory 904 MB. Peak RAM 2.2 GB.

## Notes
- On this test it is worse than its own base model. It isn't better on 2–3-speaker calls, even though the card reports a lower DER on 8 meeting corpora.
- Most of the Krisp gap is one file. In krisp_work_240 the user's channel goes quiet after 10.3 s: the user's speech moves to another slot mid-session (WER 37.5% → 80.2%). v2.1 put the same user on channel 1 from the start and kept them. The drift metric only checks the enrollment channel, so it misses this kind of mid-file slot switch.
- The speed is the same as v2.1 (same encoder). The T4 was throttled to 300 MHz most of the time (see the parent README).
- Not tested: ultra_low and offline configs, and 5+ speaker audio (where the 8-slot head should help).

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
