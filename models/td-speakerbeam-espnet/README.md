# TD-SpeakerBeam (ESPnet, wsj0-2mix) + RawNet3

Time-domain SpeakerBeam (Conv-TasNet-style TCN) target speaker extraction from ESPnet, trained on clean 8 kHz wsj0-2mix. This checkpoint is conditioned on a 192-dim speaker embedding of the enrollment, not on enrollment audio.
Approach: extract.
- Source: https://huggingface.co/wyz/td_speakerbeam_with_rawnet3_on_wsj0_2mix (ESPnet `egs2/wsj0_2mix/tse1`). Embedding model: https://huggingface.co/espnet/voxcelebs12_rawnet3
- License: CC-BY-4.0 (both checkpoints; commercial use: yes)
- Params: 41,469,123 (measured: TD-SpeakerBeam 12,936,257 + RawNet3 28,532,866)

## Requirements
GPU or CPU. Python 3.11. ESPnet 202511 with torch 2.5.1: ESPnet 202611 needs torchaudio ≥ 2.11, which brings a CUDA 13 torch that does not work on driver 560. Downloads 334 MB (both HF repos, including training plots).

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output out.wav --device cuda
```

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/
python ../../scripts/score.py --model-dir .
```

## Results
Test set `tsebench-v1`. Tesla T4, fp32. Offline (non-causal).

| Metric | Value |
|---|---|
| RTF (median of 3) | 0.023 (RTFx 44) |
| Algorithmic latency | whole file (non-causal TCN) |
| Load time | 12.8 s |
| Peak GPU memory | 3,226 MB |
| Peak RAM | 1,422 MB |

| Quality | Raw | TD-SpeakerBeam |
|---|---|---|
| SI-SDRi synthetic (0 / 5 / 10 dB SIR) | – | −11.7 dB (−11.6 / −6.0 / −17.4) |
| WER synthetic (corpus / median item) | 31.3% / 5.0% | 69.5% / 83.1% |
| WER Krisp (corpus / median item) | 26.5% / 17.1% | 101.4% / 96.3% |
| Leaked words / min (Krisp) | 42.0 | 78.4 |

## Notes
- **Not usable on this data.** Output is worse than the input everywhere.
- Main caveat: the checkpoint needs a speaker embedding, and the ESPnet recipe does not document which extractor made it. The data folder names say "rawnet3", and the size is 192, so I used ESPnet's RawNet3 on the 16 kHz enrollment.
  - Raw RawNet3 vectors (norm ~13) gave pure garbage (SI-SDR about −50 dB).
  - L2-normalized vectors gave a sensible output on one file (7.2 dB SI-SDR), but the full test set is still poor.
  - Attempts: (1) ESPnet 202611 had no CUDA on this driver; (2) the plain enhancement loader is the wrong task class; (3) embedding normalization and enrollment rate. Time-boxed after that.
- Even with the right embedding, it is a clean 8 kHz wsj0-2mix baseline (the xlsx calls it "baseline only"). Its output carries nothing above 4 kHz, which hurts Whisper.
- What would make it a fair test: the exact embedding extractor and normalization used in training (ask the author), or retraining the recipe on 16 kHz noisy data.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
