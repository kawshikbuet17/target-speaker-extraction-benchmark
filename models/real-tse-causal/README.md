# REAL-TSE causal baselines (WeSep BSRNN)

The official baseline models of the REAL-TSE challenge: causal BSRNN separators conditioned on the enrollment, built with a WeSep fork. VoxLock (row 31) is built on these.
Approach: extract (causal model). Variants tested:
- `tfmap_context_causal_100`: enrollment cue as a TF-map plus a context embedding. **Main result.**
- `spk_emb_causal_100`: enrollment cue as a WeSpeaker ECAPA speaker embedding (multiply fusion).

- Source: https://github.com/REAL-TSE/wesep-real-tse (commit `d9ed77d`). The checkpoints are on the Google Drive link in its README.
- License: Apache-2.0 for the code and the authors' parameters (README); the WeSpeaker ECAPA part keeps its upstream license. Commercial use: yes. (The xlsx said checkpoints are emailed after registration and the license is unclear. Both have changed: they are now public.)
- Params (measured): 27,242,122 (tfmap) · 25,049,608 (spk_emb)

## Requirements
GPU or CPU. Python 3.10, torch 2.7.1, wespeaker at the pinned commit (needs `s3prl`, `whisper`, `peft` just to import). The venv is 5.7 GB. Download: one 1.05 GB zip with all 4 checkpoints (278 MB for tfmap).

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output target.wav --device cuda          # tfmap_context_causal_100
python run.py --input mix.wav --enroll enroll.wav --output target.wav --variant spk_emb_causal_100
```

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/
python benchmark.py --testset ../../data --variant spk_emb_causal_100 --out results/spk_emb_causal_100/ --outputs outputs_spk_emb/
python benchmark.py --testset ../../data --device cpu --threads 1 --limit 1 --out results/cpu/ --outputs outputs_cpu/
python ../../scripts/score.py --model-dir .
python ../../scripts/score.py --model-dir . --outputs outputs_spk_emb --results results/spk_emb_causal_100
```

## Results
Test set `tsebench-v1`. Tesla T4, fp32. Raw mixture: WER 31.3% synthetic (median item 5.0%), 26.5% Krisp (median 17.1%), 42.0 leaked words/min.

| Variant | SI-SDRi (SIR 0 / 5 / 10) | WER synthetic (median) | WER Krisp (median) | Leaked words/min | RTF T4 | RTF CPU 1 thread |
|---|---|---|---|---|---|---|
| tfmap_context_causal_100 | **8.8 dB** (9.4 / 9.3 / 7.6) | 13.8% (3.0%) | **7.7%** (5.1%) | 3.9 | 0.042 | 1.95 |
| spk_emb_causal_100 | 2.7 dB (3.2 / 5.2 / −0.2) | 28.6% (9.1%) | 48.6% (19.2%) | 17.8 | 0.037 | 1.88 |

- Algorithmic latency: 32 ms (one 512-sample STFT window, hop 128, causal). The model was run over each whole file in one call: the output is the same as streaming, but per-chunk compute was not measured.
- CPU timing: 1 file (22.5 s), Xeon E5-2650 v3, 1 thread.
- Peak GPU memory 9.3–9.6 GB (whole files up to 103 s in one pass). Peak RAM 1.7 GB. Load time 9.6 s (tfmap).
- This run was not thermally throttled: the T4 peaked at 74–82 °C with no thermal slowdown.

## Notes
- `tfmap_context_causal_100` is the best extraction model on Krisp so far: 7.7% WER, ahead of VoxLock (9.6%) and USEF-TFGridNet. It is also strong on synthetic overlap (median item 3.0%, better than raw). It is causal with 32 ms latency, so it is a strong candidate for the real-time front end, if someone writes a streaming loop (VoxLock did exactly that).
- The speaker-embedding variant is much worse and fails on Krisp (48.6%). The TF-map + context cue matters a lot.
- On 1 CPU thread it is about 2× slower than real time on this old Xeon (same as VoxLock's 1-thread result). VoxLock's int8 ONNX build is the CPU-ready version.
- Trained on clean LibriSpeech train-clean-100 mixtures (per config.yaml). Our synthetic set uses LibriSpeech test-clean, so speakers don't overlap, but the domain is close.
- Not tested: the two non-causal checkpoints (`spk_emb_100`, `tfmap_context_100`), VAD on the enrollment, and a real streaming loop.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
