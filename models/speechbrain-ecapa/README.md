# SpeechBrain ECAPA-TDNN

The classic open ECAPA-TDNN speaker embedding (VoxCeleb). Several TSE models use it as their conditioning embedding. In this repo it is also the fixed "pick" embedding for separate+pick rows (`scripts/score.py`).
Approach: speaker embedding.
- Source: https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb (rev `0f99f2d`), speechbrain 1.1.1
- License: Apache-2.0 (commercial use: yes)
- Params: 20,767,552 (measured, embedding model)

## Requirements
GPU or CPU. Python 3.10. Embedding checkpoint 83.3 MB (HF cache; `../../cache/speechbrain` holds links).

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input segment.wav --enroll enroll.wav --output emb.npy --device cuda
```

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/
python benchmark.py --testset ../../data --device cpu --threads 1 --no-quality --limit 40 --out results/cpu/ --outputs outputs_cpu/
python ../../scripts/score.py --model-dir .
```

## Results
Test set `tsebench-v1`. Tesla T4, fp32.

| Metric | Value |
|---|---|
| EER clean (12,720 trials) | 0.42% (minDCF 0.033) |
| EER hard (792 trials, 49 target) | 12.1% (minDCF 0.378) |
| RTF T4 | 0.0037 (RTFx 274) |
| RTF CPU, 1 thread (40 utterances) | 0.117 |
| Algorithmic latency | segment length (one embedding per segment; 3–8 s here) |
| Load time | 0.82 s |
| Peak GPU memory | 436 MB |
| Peak RAM | 1,188 MB (GPU run), 792 MB (CPU run) |

## Notes
- It is fine on clean pairs but the weakest embedding on the hard (noisy, overlapped) trials: 12.1% EER, against 6.1–8.2% for CAM++, WeSpeaker R34, ReDimNet2(+). For a target-speaker gate, CAM++ (row 10) or WeSpeaker ResNet34 (row 11) are better choices at similar cost.
- Because it is the fixed pick embedding in `score.py`, separate+pick results (e.g. TIGER) could improve slightly with a stronger embedding. TIGER's pick already agrees with the SI-SDR oracle on 96% of files.
- Not tested: score normalization and other SpeechBrain speaker models.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
