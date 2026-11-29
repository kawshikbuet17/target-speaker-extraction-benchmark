# DeepFilterNet3

Real-time noise suppression at 48 kHz. It removes noise, not voices: it has no idea who the target is.
Approach: enhance (comparison baseline, scored like extract).
- Source: https://github.com/Rikorose/DeepFilterNet (PyPI `deepfilternet` 0.5.6, latest release, 2023-08)
- License: MIT / Apache-2.0 (commercial use: yes)
- Params: 2,135,484 (measured)

## Requirements
GPU or CPU. Python 3.10. Needs torch 2.0.1 / torchaudio 2.0.2: 0.5.6 imports `torchaudio.backend`, which newer torchaudio removed. Weights 8.7 MB (downloaded to `../../cache/xdg/DeepFilterNet`).

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --output out.wav --device cuda
```
16 kHz input is resampled to 48 kHz for the model, then back to 16 kHz.

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/
python ../../scripts/score.py --model-dir .
```

## Results
Test set `tsebench-v1` (24 synthetic + 10 Krisp files). Tesla T4, fp32, Python API (whole file per call).

| Metric | Value |
|---|---|
| RTF (median of 3) | 0.0083 (RTFx 121), includes resampling |
| Algorithmic latency | 40 ms (card, DeepFilterNet3 paper; not measured) |
| Load time | 2.1 s |
| Peak GPU memory | 1,628 MB |
| Peak RAM | 2,747 MB |

| Quality | Raw mixture | After DeepFilterNet3 |
|---|---|---|
| WER synthetic (corpus) | 31.3% | 61.6% |
| WER synthetic (median item) | 5.0% | 42.3% |
| WER real Krisp (corpus) | 26.5% | 25.8% |
| WER real Krisp (median item) | 17.1% | 10.5% |
| Leaked background words / min (Krisp) | 42.0 | 22.4 |
| SI-SDRi (synthetic) | – | −1.5 dB |

## Notes
- On the synthetic mixtures (equal-level LibriSpeech voices, 0–10 dB SIR) it makes things worse. It attenuates the overlapped regions, target included. On one file (`syn_004`), Whisper then falls into a repetition loop (497% WER). That single file drives the corpus WER, so the median per item is also shown.
- On real Krisp recordings it helps. The background voice there is farther from the mic and quieter, so it looks more like noise. Leaked words drop by about half and the median WER goes from 17% to 10%.
- It is a baseline only: it does not use the enrollment and cannot pick a speaker.
- Not tested: the streaming Rust / LADSPA build (`deep-filter` binary), so per-chunk compute is not measured. CPU timing was not run.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
