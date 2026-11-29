# VoxLock

Streaming target-speaker extraction on CPU. Give it a 3 s voice sample of the user, push call audio in 40 ms chunks, and it returns only the user's voice.
Approach: extract. Variants tested: `int8` (the default, main result) and `fp32`.

- Source: https://github.com/arbazsiddiqui/voxlock (pip `voxlock` 1.3.1), weights https://huggingface.co/arbazsiddiqui/voxlock (`onnx/v2`, rev `2413b29`)
- License: Apache-2.0 (commercial use: yes)
- Params (measured): 24.5M (enroll + chunk ONNX graphs). The card says 27M.

## Requirements
CPU only (ONNX Runtime). Python 3.11. Download: 78 MB (int8) / 99 MB (fp32), in `../../cache/hf`.

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mixture.wav --enroll enroll.wav --output target.wav --precision int8
```

## Benchmark
```bash
python benchmark.py --device cpu --precision int8 --out results/
python benchmark.py --device cpu --precision fp32 --out results/fp32/ --outputs outputs_fp32/
python benchmark.py --device cpu --precision int8 --threads 4 --limit 1 --out results/int8_4t/ --outputs outputs_int8_4t/
python ../../scripts/score.py --model-dir .
python ../../scripts/score.py --model-dir . --outputs outputs_fp32 --results results/fp32
```

## Results
Test set `tsebench-v1`. CPU: Xeon E5-2650 v3 (2014). Streaming, 40 ms chunks. Raw mixture for reference: WER 31.3% synthetic / 26.5% Krisp, 42.0 leaked words/min.

| Variant | Threads | SI-SDRi | WER synthetic | WER Krisp | Leaked words/min (Krisp) | RTF | Chunk p95 | Real-time OK | Peak RAM |
|---|---|---|---|---|---|---|---|---|---|
| int8 | 1 | 7.9 dB | 14.4% | 9.6% | 7.2 | 1.42 | 61.9 ms | no | 234 MB |
| fp32 | 1 | 8.0 dB | 14.4% | 12.1% | 11.9 | 1.51 | 65.2 ms | no | 270 MB |
| int8 | 4 | (same model) | | | | 0.81 | 38.9 ms | yes (just) | 226 MB |

The 4-thread row was timed on 1 file (22.5 s, 1,689 chunks). The 1-thread rows use the full 195.8 s timing subset.

- Algorithmic latency: 64 ms (40 ms chunk + 24 ms model delay).
- First-output latency: 186 ms (int8, 1 thread), including encoding the voice sample.
- Median per-item WER (int8): synthetic 2.9% (raw 5.0%), Krisp 5.0% (raw 17.1%).
- Load time 0.16 s.

## Notes
- Best Krisp WER so far among low-latency (under 100 ms) models: WER 26.5% → 9.6%, leaked words 42 → 7.2 per minute. LS-EEND gets 8.3% but with about 1 s latency. Hush leaks fewer words (1.5/min) but its Krisp WER is 14.8% and it makes the synthetic set worse.
- On this old Xeon, one thread does not keep up (57 ms per 40 ms chunk). The card says one thread keeps up on a newer CPU (not verified here). With 4 threads it keeps up, just barely.
- int8 beat fp32 on Krisp (9.6% vs 12.1%). The synthetic scores are the same, so this is likely run-to-run noise on a few Krisp files, not a real int8 gain.
- The card reports results on the Krisp benchmark, so the authors may have tuned on it. Training data per the card: LibriSpeech and AMI. Not checked whether LibriSpeech test-clean (our synthetic set) was left out.
- It is built on the REAL-TSE baseline (WeSep) with a WeSpeaker ECAPA speaker encoder.
- Not tested: `int8-full`, `fp16`, 20 ms chunks, and the 8 kHz telephony path.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
