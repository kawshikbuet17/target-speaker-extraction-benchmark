# TIGER (speech)

Tiny blind 2-speaker separation model (under 1M params). It splits the mixture into 2 streams. The stream closest to the enrollment is then kept.
Approach: separate + pick.
- Source: https://huggingface.co/JusperLee/TIGER-speech, code: https://github.com/JusperLee/TIGER (commit `9f18d4a`)
- License: Apache-2.0 weights, MIT code (commercial use: yes)
- Params: 821,932 (measured)

## Requirements
GPU recommended (CPU works, but slowly). Python 3.10. Weights 3.4 MB. The `setup.sh` script clones the TIGER code into `repo/` (gitignored).
GPU memory grows with input length: about 2.1 GB allocated for 20 s, and it runs out of memory on ~100 s on a shared T4. That is why `run.py` and `benchmark.py` process 10 s windows.

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output out.wav --device cuda
```
Writes `out_s0.wav` and `out_s1.wav`. TIGER does not use the enrollment. The pick step (ECAPA cosine to the enrollment) is in `../../scripts/score.py`.

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/
python ../../scripts/score.py --model-dir .
```

## Results
Test set `tsebench-v1` (24 synthetic + 10 Krisp files). Tesla T4, fp32, offline, 10 s windows with 2 s overlap.

| Metric | Value |
|---|---|
| RTF (median of 3) | 0.169 (RTFx 5.9) |
| Algorithmic latency | 10 s (separation window; offline, chunked) |
| Load time | 1.15 s |
| Peak GPU memory | 1,364 MB |
| Peak RAM | 1,180 MB |

| Quality | Raw mixture | After TIGER + pick |
|---|---|---|
| WER synthetic | 31.3% | 17.8% |
| WER synthetic (median item) | 5.0% | 3.3% |
| WER real (Krisp) | 26.5% | 15.0% |
| WER real (Krisp, median item) | 17.1% | 5.9% |
| Leaked background words / min (Krisp) | 42.0 | 15.0 |
| SI-SDRi (synthetic) | – | 8.2 dB (0 dB SIR: 5.5, 5 dB: 10.2, 10 dB: 9.0) |
| Pick agrees with SI-SDR oracle | – | 95.8% |

Reference: Whisper on the clean target gives 2.2% WER on the synthetic set.

## Notes
- The model has no streaming mode. Chunking is my addition. Each 10 s window's stream order is matched to the previous window by correlation on the 2 s overlap, then the windows are crossfaded. A wrong match swaps speakers mid-file, which would show up as leaked words.
- Mixtures with 2 interferers have 3 speakers. TIGER still outputs 2 streams, so one stream holds 2 voices.
- The timed passes varied a lot (28.8 / 33.1 / 43.3 s) because the host was busy (load average ~11). The median is reported.
- Not tested: the DnR (dialog / music / effects) variant, and CPU timing.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
