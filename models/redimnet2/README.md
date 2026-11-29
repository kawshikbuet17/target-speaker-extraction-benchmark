# ReDimNet2 (B0–B6)

Speaker embedding models (ReDimNet2 family, 7 sizes). In this pipeline they verify that a speech segment belongs to the enrolled user.
Approach: speaker embedding. Tested here: B0, B2, B6 (VoxCeleb2, large-margin fine-tuned `lm` checkpoints).
- Source: https://github.com/PalabraAI/redimnet2 (torch.hub, commit `c5bbe0b`, weights from the GitHub `v1.0.0` release)
- The xlsx link https://huggingface.co/PalabraAI/redimnet2 returns 401 (private or removed). The GitHub repo is the working source.
- License: MIT (commercial use: yes)
- Params (measured): B0 1,115,220 · B2 3,677,760 · B6 12,394,784

## Requirements
GPU or CPU. Python 3.10. Checkpoints: B0 5.6 MB, B2 15.9 MB, B6 50.9 MB (in `../../cache/torch/hub/checkpoints`).

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input segment.wav --enroll enroll.wav --output emb.npy --model b6 --device cuda
```
Prints the cosine similarity between the segment and the enrollment.

## Benchmark
```bash
python benchmark.py --testset ../../data --model b6 --out results/
python benchmark.py --testset ../../data --model b0 --out results/b0/ --outputs outputs_b0/
python benchmark.py --testset ../../data --model b2 --out results/b2/ --outputs outputs_b2/
python benchmark.py --testset ../../data --model b6 --device cpu --threads 1 --no-quality --limit 40 --out results/b6_cpu/ --outputs outputs_b6_cpu/
python ../../scripts/score.py --model-dir .
python ../../scripts/score.py --model-dir . --outputs outputs_b0 --results results/b0
python ../../scripts/score.py --model-dir . --outputs outputs_b2 --results results/b2
```

## Results
Test set `tsebench-v1`. GPU: Tesla T4, fp32. RTF = extraction time per second of audio (one call per 3–8 s utterance, median of 3 passes).

| Variant | Params | EER clean | EER hard | minDCF hard | RTF T4 | RTF CPU 1 thread | Peak GPU mem | Peak RAM (GPU run) |
|---|---|---|---|---|---|---|---|---|
| B0 | 1.1M | 0.33% | 6.1% | 0.41 | 0.0083 | 0.035 | 264 MB | 1,067 MB |
| B2 | 3.7M | 0.42% | 12.2% | 0.34 | 0.0084 | not measured | 470 MB | 1,080 MB |
| B6 | 12.4M | 0.00% | 8.2% | 0.24 | 0.0114 | 0.442 | 1,762 MB | 1,102 MB |

- Algorithmic latency: the segment length (one embedding per input segment; 3–8 s utterances here).
- Clean: 12,720 LibriSpeech trials (240 target), clean against clean.
- Hard: 792 trials (49 target), clean enrollment against crops of the noisy mixtures (target over interferers at 0–10 dB SIR, or interferer only).
- CPU timing used 40 utterances (212 s of audio) and timing only (`--no-quality`). B2 CPU timing was not run.

## Notes
- The clean list is too easy: B6 makes no errors on it. The hard list is closer to how a gate is used, but it has only 49 target trials, so 1 trial moves EER by about 2 points. The B0 / B2 / B6 order on the hard list is within that noise.
- Overlapped speech hurts every variant: EER goes from under 0.5% to 6–12%. A gate should score clean single-speaker segments where it can.
- B6 is heavy on CPU (RTF 0.44 with 1 thread). B0 is cheap enough for per-segment checks on CPU (RTF 0.035).
- Not tested: B1, B3, B4, B5, the `ptn` and `dis` checkpoints, and the VoxBlink2 / CN-Celeb variants.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
