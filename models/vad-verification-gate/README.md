# VAD + speaker-verification gate (DIY)

The simplest target-user gate. Silero VAD finds speech. Each speech region is cut into 1 s blocks, and a block is kept only if its CAM++ embedding is close to the enrollment. Everything else is muted.
Approach: gate.

```
mix ──► Silero VAD (32 ms chunks) ──► speech regions ──► 1 s blocks
                                                          │
enroll ──► CAM++ embedding ──────────► cosine(block, enroll) ≥ threshold ? keep : mute
```

- Parts: Silero VAD 6.3 (https://github.com/snakers4/silero-vad) + 3D-Speaker CAM++ VoxCeleb (`iic/speech_campplus_sv_en_voxceleb_16k` v1.0.2, code commit `065629c`)
- License: MIT + Apache-2.0 (commercial use: yes)
- Params: 7,419,809 (measured: Silero 16 kHz 243,585 + CAM++ 7,176,224)

## Requirements
GPU or CPU. Python 3.10. Weights 29 MB (CAM++) plus 2 MB (Silero, inside the pip package).

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output segments.json --output-wav gated.wav --device cuda
python run.py --input mix.wav --enroll enroll.wav --output segments.json --threshold 0.3   # looser gate
```

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/
python benchmark.py --testset ../../data --device cpu --threads 1 --out results/cpu/ --outputs outputs_cpu/
python ../../scripts/score.py --model-dir .
python ../../scripts/gate_sweep.py --model-dir .        # threshold sweep from saved block scores
```

## Results
Test set `tsebench-v1` (24 synthetic + 10 Krisp files).

Speed (1 s decision blocks):

| Metric | Tesla T4 | CPU, 1 thread |
|---|---|---|
| RTF (median of 3) | 0.084 | 0.088 |
| Algorithmic latency | 1,032 ms (1 s block + 32 ms VAD chunk) | same |
| Block compute mean / p50 / p95 / max | 91 / 89 / 108 / 139 ms | 94 / 92 / 124 / 178 ms |
| Real-time OK (p95 < 1 s) | yes | yes |
| Load time | 1.09 s | – |
| Peak GPU memory | 200 MB | – |
| Peak RAM | 1,267 MB | 886 MB |

Quality at two thresholds:

| Metric | Raw | Threshold 0.515 (calibrated beforehand) | Threshold 0.3 (picked on this test set) |
|---|---|---|---|
| Target frames P / R / F1, synthetic | – | 0.999 / 0.188 / 0.317 | 0.939 / 0.602 / 0.733 |
| Target frames P / R / F1, Krisp | – | 0.995 / 0.532 / 0.693 | 0.958 / 0.914 / 0.935 |
| WER Krisp (corpus / median item) | 26.5% / 17.1% | 45.7% / 47.0% | **8.7% / 6.4%** |
| WER synthetic (corpus / median item) | 31.3% / 5.0% | 80.7% / 87.6% | 40.9% / 42.2% |
| Leaked words / min (Krisp) | 42.0 | 2.1 | 1.3 |

Threshold sweep (target-frame F1, from `scripts/gate_sweep.py`):

| Threshold | Syn P | Syn R | Syn F1 | Krisp P | Krisp R | Krisp F1 |
|---|---|---|---|---|---|---|
| 0.2 | 0.889 | 0.759 | 0.819 | 0.913 | 0.937 | 0.925 |
| 0.3 | 0.939 | 0.602 | 0.733 | 0.958 | 0.914 | 0.935 |
| 0.4 | 0.951 | 0.477 | 0.635 | 0.985 | 0.804 | 0.885 |
| 0.515 | 0.999 | 0.188 | 0.317 | 0.995 | 0.532 | 0.693 |

## Notes
- The threshold is the key setting. 0.515 is CAM++'s EER point on clean 3–8 s LibriSpeech pairs, set before the test. On 1 s noisy blocks the scores are much lower, so that threshold mutes most of the target. 0.3 works much better, but it was picked on this test set, so treat those numbers as optimistic. In production, calibrate on 1 s blocks from your own audio.
- On Krisp (target near the mic, background talker farther away) the 0.3 gate gives the best WER of all rows so far (8.7%), with almost no leakage.
- On synthetic mixtures (equal-level overlapping talkers) every gate fails in the same way. A block with overlap is either kept, which leaks the interferer, or muted, which loses the target. WER goes up. This is the "fails when people talk over each other" caveat from the xlsx.
- The 1 s block sets the latency (about 1 s). Shorter blocks cut the delay but make embeddings noisier.
- Not tested: other block sizes, overlap between blocks, and other embeddings (ReDimNet2-B0 and WeSpeaker are drop-in options, see their rows).

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
