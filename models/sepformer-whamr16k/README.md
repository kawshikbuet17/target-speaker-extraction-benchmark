# SepFormer (WHAMR! 16 kHz, SpeechBrain)

Blind 2-speaker separation, trained on noisy, reverberant mixtures (WHAMR!) at 16 kHz. It splits the mixture into 2 streams.
Hard mode: the stream closest to the enrollment is kept. Soft mode: no enrollment, every stream is one speaker.
Approach: separate (+ pick). Extra candidate for soft mode, not a row of the xlsx.
- Source: https://huggingface.co/speechbrain/sepformer-whamr16k (SpeechBrain 1.1.1)
- License: Apache-2.0 code and weights (commercial use: yes)
- Params: 25,679,361 (measured)

## Requirements
GPU recommended. Python 3.10. Weights 113 MB (HF cache; the HF repo is 319 MB with training state, only the model files are fetched).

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
| RTF (median of 3) | 0.279 (RTFx 3.6) |
| Algorithmic latency | 10 s (separation window; offline, chunked) |
| Load time | 0.84 s |
| Peak GPU memory | 1,910 MB |
| Peak RAM | 1,055 MB |

The T4 was thermally throttled for 50% of the run (SM clock median 450 MHz, max 85 °C), so the RTF is pessimistic.

Hard mode (pick the stream by the enrollment):

| Quality | Raw mixture | After SepFormer + pick |
|---|---|---|
| WER synthetic | 31.3% | 18.4% |
| WER synthetic (median item) | 5.0% | 3.4% |
| WER real (Krisp) | 26.5% | 38.9% (worse) |
| WER real (Krisp, median item) | 17.1% | 19.2% |
| Leaked background words / min (Krisp) | 42.0 | 19.3 |
| SI-SDRi (synthetic) | – | 2.3 dB (0 dB SIR: 4.9, 5 dB: 4.2, 10 dB: −2.3) |
| Pick agrees with SI-SDR oracle | – | 95.8% |

Soft mode (no enrollment, `scripts/score_soft.py`):

| Quality | Value |
|---|---|
| All-speaker SI-SDRi (synthetic) | 4.9 dB |
| Streams (true: synthetic 2–3, Krisp 2) | always 2 |
| WER synthetic, oracle / blind pick | 17.8% / 96.1% |
| WER Krisp, oracle / blind pick | 25.6% / 105.1% |

## Notes
- Much weaker than MossFormer2 (11.0 dB) and TIGER (8.2 dB) here. At 10 dB SIR the output is worse than the mixture. Our mixtures are dry (no reverb); this model is trained to also remove reverb and noise, which may distort dry speech (not verified).
- Not a chunking problem: on 3 items, whole-file and chunked output give the same best SI-SDR (9.0 vs 8.8, 12.5 vs 12.5, 5.5 vs 5.5 dB).
- Chunking: 10 s windows, 2 s overlap, stream order aligned by correlation (`tsebench_common.separation.chunked`). Each stream is scaled to the mixture RMS.
- Not tested: CPU timing, the other SepFormer checkpoints (WSJ0-2mix and Libri3Mix are 8 kHz).

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
