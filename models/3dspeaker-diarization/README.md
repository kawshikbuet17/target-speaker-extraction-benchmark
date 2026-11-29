# 3D-Speaker diarization pipeline + enrollment pick

Alibaba 3D-Speaker's clustering diarization: FSMN VAD, CAM++ (zh-en "advanced") embeddings on 1.5 s windows, spectral clustering. For the target user, I keep the diarized speaker(s) closest to the enrollment, using the pipeline's own CAM++.
Approach: gate (offline 2nd pass).
- Source: https://github.com/modelscope/3D-Speaker (`speakerlab/bin/infer_diarization.py`, commit `065629c`), models from ModelScope (`iic/speech_campplus_sv_zh_en_16k-common_advanced`, `iic/speech_fsmn_vad_zh-cn-16k-common-pytorch`)
- License: Apache-2.0 (commercial use: yes)
- Params: 6,848,544 (measured: CAM++ + FSMN VAD)

## Requirements
GPU or CPU. Python 3.10. Models 33 MB (in `../../cache/modelscope`). Pins: `transformers<4.50` (newer versions refuse torch 2.5.1) and `datasets==3.1.0` (ModelScope imports it).
Overlap mode (`include_overlap=True`) needs the gated `pyannote/segmentation-3.0`. It returned HF 403 at test time, so it was not tested.

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output segments.json --output-wav gated.wav --device cuda
python run.py --input mix.wav --enroll enroll.wav --output segments.json --tau 0.3939    # all speakers >= tau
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
| RTF (median of 3) | 0.0195 (RTFx 51) |
| Algorithmic latency | whole file (offline clustering) |
| Load time | 6.9 s (ModelScope pipeline init) |
| Peak GPU memory | 618 MB |
| Peak RAM | 1,787 MB |

| Quality | Raw | Best speaker | All speakers with cosine ≥ τ = 0.3939 |
|---|---|---|---|
| Target frames P / R / F1, synthetic | – | 0.734 / 0.901 / 0.809 | 0.738 / 0.917 / 0.818 |
| Target frames P / R / F1, Krisp | – | 0.978 / 0.989 / 0.983 | same |
| WER Krisp (corpus / median item) | 26.5% / 17.1% | **6.1% / 4.6%** | same |
| WER synthetic (corpus / median item) | 31.3% / 5.0% | 31.3% / 21.5% | 31.7% / 21.5% |
| Leaked words / min (Krisp) | 42.0 | 0.8 | 0.8 |

## Notes
- On Krisp it is the best gate so far: 98% target-frame F1 and 6.1% WER. It often finds only 1 speaker there (18 of 34 files overall), but the FSMN VAD already skips most of the quieter background talker, so little leaks through.
- On the synthetic set (equal-level talkers) it usually merges speakers: 1–2 found where there are 2–3. It keeps too much, so WER does not improve. Without the overlap mode, overlapped speech gets one label.
- Fast on the GPU (RTF 0.02), but the ModelScope/FunASR stack is heavy (load 6.9 s, venv about 6 GB).
- Not tested: overlap mode (gated), oracle speaker count, and CPU timing.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
