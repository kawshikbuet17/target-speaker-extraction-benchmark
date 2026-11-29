# sherpa-onnx speaker diarization + enrollment pick

Offline speaker diarization in C++/ONNX Runtime, with no torch: pyannote segmentation-3.0 (ONNX), CAM++ embeddings, fast clustering. For the target user, I keep the diarized speaker(s) closest to the enrollment.
Approach: gate (offline 2nd pass).
- Source: https://github.com/k2-fsa/sherpa-onnx (PyPI `sherpa-onnx` 2.0.3). Models from k2-fsa GitHub releases: `sherpa-onnx-pyannote-segmentation-3-0` and `3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx`
- License: Apache-2.0 (sherpa-onnx), MIT (pyannote segmentation-3.0, re-hosted by k2-fsa and not gated there), Apache-2.0 (CAM++). Commercial use: yes
- Params: 8,729,279 (measured: segmentation ONNX + CAM++ ONNX)

## Requirements
CPU (this pip build). Python 3.10. Models 36 MB in `../../cache/sherpa-onnx`. No HF token needed.

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output segments.json --output-wav gated.wav               # best speaker
python run.py --input mix.wav --enroll enroll.wav --output segments.json --output-wav gated.wav --tau 0.4525  # all speakers >= tau
```

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/        # writes outputs/ (best) and outputs_thr/ (tau)
python ../../scripts/score.py --model-dir .
python ../../scripts/score.py --model-dir . --outputs outputs_thr --results results/thr
```

## Results
Test set `tsebench-v1`. CPU: Xeon E5-2650 v3, 1 thread (ONNX Runtime). Offline, whole file.

| Metric | Value |
|---|---|
| RTF (median of 3) | 0.169 (RTFx 5.9) |
| Algorithmic latency | whole file (offline clustering) |
| Load time | 1.37 s |
| Peak RAM | 387 MB |

| Quality | Raw | Best speaker | All speakers with cosine ≥ τ = 0.4525 |
|---|---|---|---|
| Target frames P / R / F1, synthetic | – | 0.829 / 0.945 / 0.883 | 0.791 / 0.964 / 0.869 |
| Target frames P / R / F1, Krisp | – | 0.998 / 0.894 / 0.943 | 0.998 / 0.939 / 0.967 |
| WER Krisp (corpus / median item) | 26.5% / 17.1% | 9.7% / 4.1% | **6.2% / 4.1%** |
| WER synthetic (corpus / median item) | 31.3% / 5.0% | 24.6% / 13.3% | 25.1% / 14.4% |
| Leaked words / min (Krisp) | 42.0 | 0.8 | 0.8 |

τ is the EER point of the same CAM++ ONNX on the clean LibriSpeech trials. It is fixed before the test mixtures are seen.

## Notes
- This is the best gate so far on both sets. Speaker counting is sensible: 1–4 speakers per file, against 7–19 for `diarize`. On Krisp it removes almost all background speech (0.8 leaked words per minute) and keeps about 94% of target frames.
- It is the first gate that lowers synthetic WER. The segmentation model handles overlap, so overlapped regions stay with the target instead of being muted. That is why recall is high (0.95) and precision lower (0.83): some interferer speech in overlaps is kept.
- C++/ONNX only, with no torch or GPU, and a small RAM footprint. It is a practical "2nd pass" on a growing buffer.
- Not tested: other clustering thresholds, other embedding models (WeSpeaker ResNet34, TitaNet), the CUDA build, and the streaming use of the embedding API.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
