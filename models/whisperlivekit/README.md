# WhisperLiveKit + enrollment prefeed

A ready-made streaming Whisper + diarization server. Here it runs in-process (through its own test harness) with the faster-whisper backend, the LocalAgreement policy, Whisper large-v3-turbo (the same model as our reference ASR) and its streaming Sortformer v2 diarizer. The user's enrollment is played first; the user's transcript = the words of the speaker heard during the enrollment.
Approach: target-speaker ASR (framework).

```
[enroll.wav][0.3 s silence][ live mixture ... ]  --real time-->  WhisperLiveKit
     Whisper large-v3-turbo (LocalAgreement)  +  Sortformer v2 diarization
     -> words tagged with speaker labels -> keep the label that owns the enrollment words
```

- Source: https://github.com/QuentinFuxa/WhisperLiveKit (pip `whisperlivekit` 0.2.28)
- License: MIT (WLK code); Whisper MIT; Sortformer v2 NVIDIA Open Model License. The default SimulStreaming policy is dual-licensed, so it was **not** used. Commercial use: yes (with LocalAgreement).
- Params: not counted (framework). Whisper large-v3-turbo 809M (card) + Sortformer v2 ~117M (card).

## Requirements
GPU. Python 3.12, whisperlivekit 0.2.28 with the `diarization-sortformer` extra (NeMo 3.0.0), faster-whisper 1.2.1, torch 2.8.0. The venv is 7.7 GB. Models: Whisper large-v3-turbo (CTranslate2) and `nvidia/diar_streaming_sortformer_4spk-v2`.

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
python benchmark.py --testset ../../data --out results/     # plays all 34 items in real time (~17 min of audio)
python ../../scripts/score.py --model-dir .
```

## Results
Test set `tsebench-v1`. Tesla T4. One real-time pass (wall time = audio time, so no RTF; speed = how far behind it falls).

| Metric | Raw Whisper reference on the mixture | WhisperLiveKit target transcript |
|---|---|---|
| WER synthetic (corpus / median item) | 31.3% / 5.0% | 48.0% / 35.4% |
| WER Krisp (corpus / median item) | 26.5% / 17.1% | 25.8% / 15.5% |
| Leaked words / min (Krisp) | 42.0 | 7.7 |

| Speed (T4, throttled) | Value |
|---|---|
| Word commit latency, median / p90 / max | 15.3 s / 68.6 s / 122 s |
| Time to flush after the audio ends, median / max | 8.4 s / 64.9 s |
| Whisper call time, mean per item | 3.1 s |
| SM clock median (max) / max temp / time throttled | 300 (1,485) MHz / 92 °C / 99% |
| Load time | 19.8 s |
| Peak GPU memory / peak RAM | 2,178 MB / 2.9 GB |

## Notes
- **On this T4 it can't keep up with real time, so these quality numbers say more about the hardware than about WLK.** The GPU ran at 300 MHz for 99% of the run and reached 92 °C (slowdown limit 93 °C). Each Whisper call took about 3 s, so audio queued up: words came out a median 15 s late, up to 2 minutes. Falling this far behind likely costs words (how WLK handles the backlog was not checked). On a cool GPU it should do much better (not measured).
- Even so, the gate part works: leaked background words drop from 42 to 7.7 per minute on Krisp. The target pick took speaker label 1 (the first speaker) in every file.
- Synthetic WER is worse than raw (31.3% → 48.0%). Part of that is lag and part is diarization: overlapped target words given to another speaker are lost. syn_007 produced no target words at all.
- WLK uses its own Whisper settings (streaming buffer, VAD/VAC), not the reference settings, so the WER is not directly comparable with the gate rows.
- Not tested: SimulStreaming (license), the diart diarization backend, smaller Whisper models (which would keep up better on this GPU), and faster-than-real-time playback.


## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
