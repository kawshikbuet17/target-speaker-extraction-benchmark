# NeMo cascaded diarizer (TitaNet + MSDD) + enrollment pick

NVIDIA's older clustering pipeline: MarbleNet VAD, TitaNet-L embeddings at 5 scales (1.5–0.5 s), spectral clustering, then the MSDD decoder, which refines the result and allows 2 overlapping speakers. To get the target user, I embed each diarized speaker with the pipeline's own TitaNet and keep the speaker closest to the enrollment.
Approach: gate (offline 2nd pass).

```
mix.wav -> MarbleNet VAD -> TitaNet multiscale embeddings -> clustering -> MSDD -> speakers
enroll.wav -> TitaNet --------------------------- cosine to each speaker --> keep best -> segments
```

- Source: https://docs.nvidia.com/nemo/speech/latest/asr/speaker_diarization/models.html (NeMo `NeuralDiarizer`; models `diar_msdd_telephonic` and `vad_multilingual_marblenet` from NGC)
- License: NeMo code Apache-2.0. The two NGC model cards say "covered by the NGC Terms of Use" (not CC-BY), so commercial use is unclear; check those terms.
- Params (measured): 28,838,457 (MarbleNet 91,378 + TitaNet-L 25,325,040 + MSDD decoder 3,422,039)

## Requirements
GPU (or CPU, slower). Python 3.11, **NeMo 2.5.3** (MSDD was removed in NeMo 3.0), torch 2.6.0. Weights 103 MB, downloaded from NGC (no token).

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output segments.json --output-wav gated.wav --device cuda
python run.py --input mix.wav --enroll enroll.wav --output segments.json --tau 0.361     # all speakers >= tau
```

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/      # writes outputs/ (best) and outputs_thr/ (tau)
python ../../scripts/score.py --model-dir .
python ../../scripts/score.py --model-dir . --outputs outputs_thr --results results/thr
```

## Results
Test set `tsebench-v1`. Tesla T4, fp32. Offline, whole file.

| Metric | Value |
|---|---|
| RTF (median of 3) | 0.050 (RTFx 19.8) |
| Algorithmic latency | whole file (offline clustering) |
| Load time | 4.23 s |
| Peak GPU memory | 1,912 MB |
| Peak RAM | 2,541 MB |

| Quality | Raw | Best speaker |
|---|---|---|
| Target frames P / R / F1, synthetic | – | 0.816 / 0.892 / 0.852 |
| Target frames P / R / F1, Krisp | – | 0.978 / 0.948 / 0.963 |
| WER Krisp (corpus / median item) | 26.5% / 17.1% | **6.1% / 3.5%** |
| WER synthetic (corpus / median item) | 31.3% / 5.0% | 27.4% / 15.8% |
| Leaked words / min (Krisp) | 42.0 | **0.8** |

The τ pick (all speakers with cosine ≥ τ = 0.361, the TitaNet EER point on clean trials) gave the same output on every file, because no second speaker reached τ. `results/thr/` is kept for completeness.

## Notes
- One of the best Krisp gates: 6.1% WER, the same as the 3D-Speaker pipeline. Only DiariZen-Large is lower (5.7%). Its median item WER (3.5%) ties DiariZen-Large for the best so far. Leaked words (0.77 per minute) match the floor that pyannote 3.1, SUPlime and DiariZen also reach.
- On synthetic overlap it hurts the median item (5.0% → 15.8%). The target loses speech where it overlaps interferers. It also undercounts: 4 of 24 synthetic files came out as 1 speaker.
- The pipeline takes a file path, so each mixture is written to a temp 16 kHz wav. This is included in the timing.
- NeMo API default config (close to the `diar_infer_telephonic` recipe: VAD onset/offset 0.1, MSDD sigmoid threshold 0.7). Not tuned.
- Not tested: `diar_infer_meeting` / general configs, oracle speaker count, and CPU timing.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
