# WhisperX (target transcript)

Whisper (faster-whisper, batched) + wav2vec2 word alignment + pyannote community-1 diarization in one tool. Each word gets a speaker. For the target user, I keep the words of the speaker whose embedding is closest to the enrollment.
Approach: TS-ASR (word-to-speaker assignment). It replaces Whisper rather than gating its input.
- Source: https://github.com/m-bain/whisperX (PyPI `whisperx` 3.8.6)
- License: BSD-2-Clause (WhisperX), CC-BY-4.0 (community-1, gated), MIT (Whisper). Commercial use: yes
- Params: 8,107,601 for diarization (measured), plus Whisper large-v3-turbo (~809M, card) and the wav2vec2 aligner (94,393,245, measured). Only the diarization part is counted in the table.

## Requirements
GPU. Python 3.11, torch 2.8.0. Peak GPU memory 5.6 GB. Downloads: Whisper large-v3-turbo (~1.6 GB), wav2vec2 aligner (~360 MB), pyannote community-1 (33 MB).
```bash
export HF_TOKEN=<your read token>     # accept https://huggingface.co/pyannote/speaker-diarization-community-1 first
```

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output target.txt --device cuda
```
Writes the target transcript and `target.json` (all words with speakers and times).

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/
python ../../scripts/score.py --model-dir .
```

## Results
Test set `tsebench-v1`. Tesla T4. RTF includes ASR, alignment and diarization.

| Metric | Value |
|---|---|
| RTF (median of 3) | 0.268 (RTFx 3.7) |
| Algorithmic latency | whole file (offline ASR + clustering) |
| Load time | 14.2 s |
| Peak GPU memory | 5,634 MB |
| Peak RAM | 2,564 MB |

| Quality | Raw Whisper reference | WhisperX target transcript |
|---|---|---|
| WER Krisp | 26.5% | **8.5%** |
| Leaked words / min (Krisp) | 42.0 | 1.3 |
| WER synthetic | 31.3% | 62.2% |

## Notes
- On Krisp (target near the mic), word assignment works well: 8.5% WER with very little leakage, from a single tool.
- On synthetic equal-level overlap it fails, and not because of ASR or the speaker pick. Example `syn_008`: Whisper transcribes the target well (6% raw WER), and the target speaker is identified (cosine 0.74 against 0.06). But `assign_word_speakers` labels every word with the interferer, whose diarization segment covers the overlapped stretch more. One ASR stream plus "speaker with most overlap per word" cannot split overlapped speech. In a few files the two speakers' centroids are also close to each other (e.g. `syn_012`: 0.72 and 0.76).
- Its Whisper is the same model as the scoring reference, but batched with WhisperX's VAD, so its "raw" output is not identical to the reference.
- Not tested: `fill_nearest` word assignment, the exclusive diarization output, other Whisper sizes, and CPU.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
