# G-STAR Streaming Sortformer 8spk v0 + enrollment prefeed

A community fine-tune of Streaming Sortformer for up to 8 speakers, trained on English and Chinese real meeting data (per its card). It is an early release (v0). Same gate as rows 36–39.
Approach: gate (streaming).

```
[enroll.wav][0.3 s silence][ live mixture ... ] -> streaming Sortformer (8 slots) -> speaker channels
target = channel most active during the enrollment (expected: channel 0); gate = its activity (threshold 0.5)
```

- Source: https://huggingface.co/G-STAR-SA-ASR/gstar_streaming_sortformer_8spk_v0 (rev `ab3d413`)
- License: not stated on the card. The base model is under the NVIDIA Open Model License. Commercial use: unclear (ask the authors).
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

| Metric | G-STAR 8spk v0 | Base v2.1 (row 37) |
|---|---|---|
| Target F1 synthetic / Krisp | 0.915 / 0.961 | 0.961 / 0.940 |
| WER synthetic (median item) | 19.6% (5.2%) | **7.3%** (4.7%) |
| WER Krisp (median item) | **8.2%** (6.0%) | 10.1% (4.1%) |
| Leaked words / min (Krisp) | 1.0 | 0.8 |
| Channel-0 drift (enrollment channel) | 1 / 34 | 1 / 34 |

| Speed (T4, throttled) | Value |
|---|---|
| Chunk / algorithmic latency | 480 ms / 1.04 s |
| Chunk compute mean / p95 | 176 / 255 ms (real-time OK) |
| First-output latency | 1.14 s |
| RTF (includes the enrollment prefeed) | 0.404 |
| SM clock median (max) / max temp / time throttled | 300 (975) MHz / 89 °C / 99% |

Load time 15.2 s. Peak GPU memory 1,346 MB. Peak RAM 2.2 GB.

## Notes
- The opposite trade-off to Ultra-Sortformer. It is the best of the three v2.1 fine-tunes on Krisp (8.2%, better than base v2.1 at 10.1%, behind Nemotron 3 at 5.6%), with the best Krisp frame F1 of the Sortformer family (0.961). But it is the weakest on synthetic overlap (19.6%).
- Drift: in krisp_call_center_031 the enrollment landed on a channel other than 0. Picking the enrollment channel handles that.
- With no license stated, it can't be used in a product until the authors say so.
- The speed is the same as v2.1 (same encoder). The T4 was throttled (see the parent README).
- Not tested: ultra_low and offline configs, Chinese audio, and 5+ speaker audio.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
