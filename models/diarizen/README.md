# DiariZen + enrollment pick

BUT's DiariZen: a pruned WavLM + Conformer EEND segmentation model inside the pyannote 3.1 pipeline, with WeSpeaker ResNet34-LM embeddings and VBx clustering. For the target user, I embed each diarized speaker's audio (up to 20 s) with the pipeline's WeSpeaker model and keep the speaker(s) closest to the enrollment.
Approach: gate (offline 2nd pass). Variants: `large` (WavLM-Large-s80, main) and `base` (WavLM-Base-s80).
- Source: https://github.com/BUTSpeechFIT/DiariZen (commit `844f555`). Weights: https://huggingface.co/BUT-FIT/diarizen-wavlm-large-s80-md and https://huggingface.co/BUT-FIT/diarizen-wavlm-base-s80-md
- License: **CC BY-NC 4.0 weights** (commercial use: no), MIT code, WeSpeaker CC-BY-4.0
- Params (measured, segmentation + WeSpeaker): Large 76,087,406 · Base 31,808,011

## Requirements
GPU with a lot of memory: **13.5 GB peak (Large)** and 6.8 GB (Base) on the T4. Python 3.10 with torch 2.1.1 (pinned by DiariZen) and the bundled pyannote-audio fork. Downloads: 305 MB (Large), 128 MB (Base), each including the 27 MB WeSpeaker embedding.

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output segments.json --output-wav gated.wav --variant large --device cuda
python run.py --input mix.wav --enroll enroll.wav --output segments.json --variant base --tau 0.4095
```

## Benchmark
```bash
python benchmark.py --testset ../../data --variant large --out results/
python benchmark.py --testset ../../data --variant base --out results/base/ --outputs outputs_base/
python ../../scripts/score.py --model-dir .
python ../../scripts/score.py --model-dir . --outputs outputs_thr --results results/thr
python ../../scripts/score.py --model-dir . --outputs outputs_base --results results/base
python ../../scripts/score.py --model-dir . --outputs outputs_base_thr --results results/base/thr
```

## Results
Test set `tsebench-v1`. Tesla T4, fp32. Offline, whole file. τ = 0.4095 (EER point of the WeSpeaker model on the clean trials).

| Metric | Large | Base |
|---|---|---|
| RTF (median of 3) | 0.216 | 0.213 |
| Algorithmic latency | whole file (offline clustering) | same |
| Load time | 2.75 s | 1.48 s |
| Peak GPU memory | 13,472 MB | 6,782 MB |
| Peak RAM | 2,230 MB | 2,098 MB |

| Quality (best speaker / all ≥ τ) | Large | Base |
|---|---|---|
| Target frames F1, synthetic | 0.903 / 0.856 | 0.886 / 0.840 |
| Target frames F1, Krisp | 0.950 / 0.880 | 0.936 / 0.913 |
| WER Krisp corpus (raw 26.5%) | **5.7%** / 10.0% | 9.6% / 14.7% |
| WER Krisp median item (raw 17.1%) | **3.5%** / 4.5% | 4.6% / 4.6% |
| WER synthetic corpus (raw 31.3%) | 19.1% / 20.7% | 21.5% / 23.4% |
| WER synthetic median item (raw 5.0%) | 5.3% / 3.2% | 6.9% / 5.3% |
| Leaked words / min, Krisp (raw 42.0) | 0.8 / 9.0 | 6.7 / 17.8 |

## Notes
- DiariZen-Large with the best-speaker pick is the best gate on Krisp so far (5.7% WER, 3.5% median, 0.8 leaked words per minute). Among gates it is second only to LS-EEND on synthetic overlap (19.1% against 18.2%): the EEND segmentation keeps overlapping speech.
- The τ pick hurts here. On Krisp it lets the background talker's cluster in, because WeSpeaker cosines of 20 s of noisy speaker audio run high: in 4 of 10 Krisp files two diarized speakers score ≥ τ (e.g. `krisp_work_211`: 0.67 and 0.75). Use the best-speaker pick.
- Speaker counts are 1–3 per file (mostly 2).
- It is the heaviest gate so far on GPU memory (13.5 GB for Large). It still fits the T4 (15 GB), but not with other models alongside. Non-commercial weights.
- Not tested: DiariZen-Large-s80-v2, CPU timing, and long-form (hour-long) audio.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
