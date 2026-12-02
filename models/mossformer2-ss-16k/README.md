# MossFormer2_SS_16K (ClearerVoice-Studio)

Blind 2-speaker separation at 16 kHz. It splits the mixture into 2 streams.
Hard mode: the stream closest to the enrollment is kept. Soft mode: no enrollment, every stream is one speaker.
Approach: separate (+ pick). Extra candidate for soft mode, not a row of the xlsx.
- Source: https://huggingface.co/alibabasglab/MossFormer2_SS_16K, code: https://github.com/modelscope/ClearerVoice-Studio (commit `6b3774d`)
- License: Apache-2.0 code and weights (commercial use: yes)
- Params: 55,735,410 (measured)

## Requirements
GPU recommended. Python 3.10. Weights 670 MB (HF cache). The `setup.sh` script clones ClearerVoice-Studio into `repo/` (gitignored) and uses only the model code from it (no `clearvoice` package install).

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --output out.wav --device cuda
```
Writes `out_s0.wav` and `out_s1.wav`. The model does not use an enrollment. The hard-mode pick (ECAPA cosine to the enrollment) is in `../../scripts/score.py`.

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/
python ../../scripts/score.py --model-dir .            # hard mode (pick by enrollment)
python ../../scripts/score_soft.py --model-dir .       # soft mode (no enrollment)
```

## Results
Test set `tsebench-v1` (24 synthetic + 10 Krisp files). Tesla T4, fp32, offline, 10 s windows with 2 s overlap.

| Metric | Value |
|---|---|
| RTF (median of 3) | 0.476 (RTFx 2.1) |
| Algorithmic latency | 10 s (separation window; offline, chunked) |
| Load time | 2.83 s |
| Peak GPU memory | 1,656 MB |
| Peak RAM | 1,494 MB |

The T4 was thermally throttled for 45% of the run (SM clock median 540 MHz, max 85 °C), so the RTF is pessimistic.

Hard mode (pick the stream by the enrollment):

| Quality | Raw mixture | After MossFormer2 + pick |
|---|---|---|
| WER synthetic | 31.3% | 17.4% |
| WER synthetic (median item) | 5.0% | 3.3% |
| WER real (Krisp) | 26.5% | 20.8% |
| WER real (Krisp, median item) | 17.1% | 4.1% |
| Leaked background words / min (Krisp) | 42.0 | 25.8 |
| SI-SDRi (synthetic) | – | 11.0 dB (0 dB SIR: 11.1, 5 dB: 13.0, 10 dB: 8.8) |
| Pick agrees with SI-SDR oracle | – | 100% |

Reference: Whisper on the clean target gives 2.2% WER on the synthetic set.

Soft mode (no enrollment, `scripts/score_soft.py`):

| Quality | Value |
|---|---|
| All-speaker SI-SDRi (synthetic) | 11.6 dB (best of the soft models) |
| Streams (true: synthetic 2–3, Krisp 2) | always 2 |
| WER synthetic, oracle / blind pick | 17.4% / 90.8% |
| WER Krisp, oracle / blind pick | 20.8% / 137.7% |

The blind pick (the stream with the most speech) fails here: both streams are scaled to the mixture level, so the other stream's residue also counts as speech.

## Notes
- Chunking is my addition (`tsebench_common.separation.chunked`). Each 10 s window's stream order is matched to the previous window by correlation on the 2 s overlap, then the windows are crossfaded. ClearerVoice's own long-file decode does not keep the stream order between segments.
- Each stream is scaled to the mixture RMS, as ClearerVoice does.
- Mixtures with 2 interferers have 3 speakers. The model still outputs 2 streams, so one stream holds 2 voices.
- Not tested: CPU timing, the other ClearerVoice separation models.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
