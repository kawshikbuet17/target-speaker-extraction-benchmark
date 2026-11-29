# LS-EEND + enrollment prefeed

Long-form streaming end-to-end neural diarization: a causal Conformer-retention encoder plus an online attractor decoder, frame in, frame out, up to 8–10 speakers. For the target user, I feed the enrollment clip first. The speaker channel that is active during the enrollment is the target, and its activity over the live audio is the gate.
Approach: gate (streaming).

```
[enroll 3-5 s][0.3 s silence][ live mixture ... ]  ──► LS-EEND, one step per 100 ms
        │                                │
 channel most active here = target ──► keep frames where target channel prob > 0.5
```

- Source: https://github.com/Audio-WestlakeU/FS-EEND (LS-EEND folder, commit `adcdde1`). DIHARD III checkpoint `dih3.ckpt` from the repo's Google Drive link
- License: the repo has no license file (commercial use: unclear; ask the authors)
- Params: 11,183,616 (measured)

## Requirements
GPU or CPU (the CPU is as fast here). Python 3.10. Checkpoint 50 MB (in `../../cache/ls-eend`, downloaded with `gdown`). The model runs at 8 kHz; 16 kHz input is resampled.

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output segments.json --output-wav gated.wav --device cuda
```

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/
python benchmark.py --testset ../../data --device cpu --out results/cpu/ --outputs outputs_cpu/
python ../../scripts/score.py --model-dir .
```

## Results
Test set `tsebench-v1` (24 synthetic + 10 Krisp files). Frame-by-frame streaming, fp32.

| Metric | Tesla T4 | CPU (Xeon E5-2650 v3, 20 threads) |
|---|---|---|
| RTF (median of 3, includes enrollment prefeed) | 0.209 | 0.190 |
| Algorithmic latency | 1,070 ms (100 ms frame + 900 ms conv delay + 70 ms feature context) | same |
| Per-frame compute mean / p50 / p95 / max (live frames) | 17.5 / 17.5 / 23.5 / 36.3 ms | 15.7 / 15.5 / 20.4 / 34.0 ms |
| First-output latency | 1,237 ms | 1,221 ms |
| Real-time OK (p95 < 100 ms) | yes | yes |
| Load time | 0.97 s | – |
| Peak GPU memory | 206 MB | – |
| Peak RAM | 1,062 MB | 678 MB |

| Quality | Raw | LS-EEND gate |
|---|---|---|
| Target frames P / R / F1, synthetic | – | 0.915 / 0.943 / 0.928 |
| Target frames P / R / F1, Krisp | – | 0.991 / 0.899 / 0.943 |
| WER synthetic (corpus / median item) | 31.3% / 5.0% | **18.2% / 6.7%** |
| WER Krisp (corpus / median item) | 26.5% / 17.1% | 8.3% / 5.7% |
| Leaked words / min (Krisp) | 42.0 | 2.1 |
| Target off channel 0 (drift) | – | 0 of 34 files |

## Notes
- It is the best gate on the synthetic set so far. As an EEND model it outputs overlapping activities, so the target stays "on" when someone talks over it. On Krisp it is close to the best offline diarizers, while being a true streaming model.
- The enrollment-prefeed trick works: the target took channel 0 in every file. The DIHARD III checkpoint was trained on varied real data. It was not fine-tuned for this.
- The latency (~1.07 s) comes from the 9-frame convolution delay. That is fine for a "who is talking" gate feeding Whisper, too slow for instant muting.
- Per-frame cost is small, so the GPU gives no speed-up with batch size 1.
- Not tested: the simulated / CALLHOME / AMI checkpoints, hour-long streams, and thresholds other than 0.5.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
