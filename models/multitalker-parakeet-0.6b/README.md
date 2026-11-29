# multitalker-parakeet-streaming-0.6b-v1 + enrollment prefeed

NVIDIA's streaming multi-talker ASR. One Parakeet ASR instance runs per speaker, each steered by Streaming Sortformer v2.1's speaker activity, so overlapped speakers get separate transcripts. Here the enrollment is streamed first, so the user is the first speaker, and only the user's transcript is kept. It replaces Whisper (it is an ASR, not a front end).
Approach: target-speaker ASR (streaming).

```
[enroll.wav][0.3 s silence][ live mixture ... ] -> Sortformer v2.1 (who speaks when)
                                               -> Parakeet instance per speaker (cache-aware, 1.12 s chunks)
keep the speaker whose words cover the enrollment (expected: speaker_0) -> user transcript
```

- Source: https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1 (rev `8749fc7`) + https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1
- License: NVIDIA Open Model License (commercial use: yes)
- Params (measured): 739,977,225 (ASR 622,283,265 + Sortformer 117,693,960)

## Requirements
GPU (about 6 GB peak here). Python 3.12, NeMo Speech from GitHub (commit `085f576`), torch 2.8.0. Downloads: ASR 2.4 GB + Sortformer 471 MB. Follows the model card's "Method 1" (`SpeakerTaggedASR`); the card's `multitalker_transcript_config.py` dataclass is loaded from the HF download.

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output transcript.json --device cuda
```

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/
python ../../scripts/score.py --model-dir .
```

## Results
Test set `tsebench-v1`. Tesla T4, card defaults (att_context_size [70, 13], AMP). "Raw" = the Whisper reference on the mixture (a different recognizer).

| Metric | Raw Whisper on the mixture | Multitalker Parakeet, user transcript |
|---|---|---|
| WER synthetic (corpus / median item) | 31.3% / 5.0% | **12.2%** / 9.7% |
| WER Krisp (corpus / median item) | 26.5% / 17.1% | 18.5% / 15.3% |
| Leaked words / min (Krisp) | 42.0 | 1.0 |
| Target speaker picked | – | speaker_0 in 33 / 34 files (speaker_1 in 1) |

| Speed (T4, throttled) | Value |
|---|---|
| Chunk / algorithmic latency | 1.12 s / 1.12 s (cache-aware; the right context is inside the chunk) |
| Chunk compute mean / p95 | 413 / 518 ms (real-time OK) |
| First-output latency | 1.55 s |
| RTF (includes the enrollment prefeed) | 0.464 |
| SM clock median (max) / max temp / time throttled | 300 (1,590) MHz / 85 °C / 82% |
| Load time | 44.6 s |
| Peak GPU memory / peak RAM | 5,918 MB / 4.1 GB |

## Notes
- It cleans up overlap well: synthetic WER 31.3% → 12.2% and Krisp 26.5% → 18.5%, with almost no leaked words. But the median item is worse than raw Whisper on synthetic (5.0% → 9.7%). Clean single-speaker stretches come out worse than Whisper large-v3-turbo, partly because it is a different, smaller recognizer (no raw Parakeet baseline was run). The gate rows feed Whisper and are not directly comparable.
- Worst files: krisp_work_211 (77.8%) and syn_007 (73.7%), which also fail for several other models (e.g. Sortformer v2.1, WhisperLiveKit).
- Output segments carry start/end times only. With NeMo's default `sent_break_sec` of 30 s, each speaker got about one long segment, and spreading words over it let 2–3 enrollment words leak into every transcript (first run: synthetic 18.5%, leakage 39 words/min, both artifacts). `mtp_lib.py` sets `sent_break_sec = 0`, which gives one segment per streaming update (about 1.12 s) and does not change the ASR. Word times are still approximate to about one step.
- It reaches 1.12 s latency with a 0.74B-param stack; per step it costs about 0.41 s on the throttled T4.
- On pre-Ampere GPUs, NeMo's compiled FlexAttention is replaced by SDPA under the same mask (see row 36).
- Not tested: other att_context_size settings (lower latency), raw single-speaker Parakeet as a baseline, and the GGUF ports.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
