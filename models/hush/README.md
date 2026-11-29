# Hush

Real-time speech enhancement (DeepFilterNet3-based) trained to suppress background speakers as well as noise. It keeps the dominant (primary) speaker and needs no enrollment.
Approach: extract (no enrollment), scored as extract.
- Source: https://huggingface.co/weya-ai/hush, code and prebuilt library: https://github.com/pulp-vision/Hush (commit `9f6414e`)
- License: Apache-2.0 (commercial use: yes). The Linux library `libweya_nc.so` is a prebuilt binary, not built from source.
- Params: 2,281,116 (measured: sum of the 3 ONNX graphs in the bundle; the card says ~1.8M)

## Requirements
CPU only (Linux x64). Python 3.10. Disk 23.6 MB (8.6 MB ONNX bundle + 15 MB library with ONNX Runtime inside). `setup.sh` clones the repo into `repo/` (gitignored).

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --output out.wav --device cpu
```
Streams 10 ms frames through the C API (`weya_nc_process_frame`). `--enroll` is ignored.

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/ --device cpu
python ../../scripts/score.py --model-dir .
```

## Results
Test set `tsebench-v1` (24 synthetic + 10 Krisp files). CPU: Xeon E5-2650 v3. Streaming, 160-sample frames.

| Metric | Value |
|---|---|
| RTF (median of 3) | 0.077 (includes the Python per-frame loop) |
| Algorithmic latency | 20 ms (10 ms frame + 10 ms output delay, measured) |
| Frame compute mean / p50 / p95 / max | 0.77 / 0.83 / 1.48 / 3.90 ms |
| First-output latency | 21.2 ms |
| Real-time OK (p95 < 10 ms) | yes |
| Load time | 0.19 s |
| Peak RAM | 87 MB |

| Quality | Raw mixture | After Hush |
|---|---|---|
| WER real Krisp (corpus) | 26.5% | 14.8% |
| WER real Krisp (median item) | 17.1% | 5.3% |
| Leaked background words / min (Krisp) | 42.0 | 1.5 |
| WER synthetic (corpus) | 31.3% | 39.9% |
| WER synthetic (median item) | 5.0% | 27.5% |
| SI-SDRi synthetic (0 / 5 / 10 dB SIR) | – | −0.3 dB (−1.9 / 0.3 / 0.6) |

## Notes
- On real recordings with a background talker (Krisp), it is the best result so far. It removes nearly all leaked words, and its median WER is about the same as TIGER's, with no enrollment at a 20 ms latency.
- On the synthetic set it hurts. The interferers are as loud as the target (0–10 dB SIR), and the card says it was trained with competitors at 12–24 dB SIR. With no enrollment, it then sometimes keeps the wrong voice or cuts the target. Expect the same when a second person is close to the mic.
- The output delay (160 samples) is removed before scoring, so WER and SI-SDR are not hurt by a shift.
- CPU threads are set inside the prebuilt library and were not controlled.
- Not tested: the PyTorch checkpoint path (`model_best.ckpt`), and `atten_lim_db` values other than 100.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
