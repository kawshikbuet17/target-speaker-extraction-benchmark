# DiCoW v3.3 (on DiariZen-Large)

BUT-FIT's Diarization-Conditioned Whisper: Whisper large-v3-turbo with extra layers (FDDT) that read a 4-channel frame mask (Silence / Target / Non-target / Overlap) built from a diarization. It transcribes only the chosen speaker. Here the diarization and the target choice come from DiariZen-Large plus our enrollment pick (row 30).
Approach: target-speaker ASR (offline second pass).

```
mix.wav -> DiariZen-Large (row 30) -> speakers + enrollment cosine -> target speaker
        -> STNO masks (50 Hz) per speaker -> DiCoW (Whisper turbo + FDDT) -> target transcript
```

- Source: https://huggingface.co/BUT-FIT/DiCoW_v3_3 (rev `c34b64d`), inference code https://github.com/BUTSpeechFIT/DiCoW (`pipeline.py`, commit `801e213`)
- License: CC-BY-4.0 weights, Apache-2.0 code (commercial use: yes). The DiariZen weights used here are CC BY-NC 4.0, so this exact pipeline is non-commercial. A commercial setup needs another diarizer.
- Params (measured): 891,993,600

## Requirements
GPU (4.4 GB peak here). Python 3.11, transformers 4.55 (`trust_remote_code`; the model code was read before running), torch 2.5.1. Download 3.6 GB. Needs the DiariZen outputs: run `../diarizen/benchmark.py` first.

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python ../diarizen/run.py --input mix.wav --enroll enroll.wav --output diar.json      # in the diarizen env
python run.py --input mix.wav --diar diar.json --output transcript.json --device cuda
```

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/       # reads ../diarizen/outputs/<id>.json
python ../../scripts/score.py --model-dir .
```

## Results
Test set `tsebench-v1`. Tesla T4, fp32, generation defaults. "Raw" = the Whisper reference on the mixture.

| Metric | Raw Whisper on the mixture | DiCoW v3.3 user transcript |
|---|---|---|
| WER Krisp (corpus / median item) | 26.5% / 17.1% | **9.7% / 7.9%** |
| WER synthetic (corpus / median item) | 31.3% / 5.0% | 34.0% / 3.5% |
| Leaked words / min (Krisp) | 42.0 | 4.4 |

| Speed (T4, throttled) | Value |
|---|---|
| RTF, DiCoW only (median of 3) | 0.540 (RTFx 1.9) |
| RTF of the DiariZen-Large step (row 30) | 0.216 |
| Algorithmic latency | whole file (offline) |
| SM clock median (max) / max temp / time throttled | 300 (1,590) MHz / 86 °C / 83% |
| Load time | 3.1 s |
| Peak GPU memory / peak RAM | 4,446 MB / 4.4 GB |
| Disk | 3,574 MB |

## Notes
- Among the target-speaker ASR rows it is second on Krisp (9.7%, median 7.9%; WhisperX 8.5%, multitalker Parakeet 18.5%) and much better than WhisperX on synthetic overlap (34.0% vs 62.2%). Its synthetic median item (3.5%) is close to the best gates (DiariZen τ 3.2%, Nemotron 3 3.3%). When it works, the transcript is near perfect.
- But it fails hard on 6 of 24 synthetic files (WER above 100%: syn_004, 007, 012, 014, 020, 023), which pushes the corpus WER to 34%. In these files DiariZen gives two speakers almost the same enrollment cosine (for example 0.53 vs 0.52). Conditioned on the picked label, DiCoW writes out another speaker's words as well. DiariZen's own gate (row 30) also fails on 4 of these 6 files. On syn_012 and syn_020 the gate is perfect (0% WER) but DiCoW fails, so there the failure is in DiCoW's conditioning, not the pick.
- Gating Whisper with the same DiariZen output (row 30) does better on Krisp (5.7% vs 9.7%) and on synthetic corpus WER, at lower cost.
- Word times for the leakage metric are spread evenly inside Whisper timestamp segments, so they are approximate.
- Not tested: other diarizers as input (e.g. a commercial-friendly one such as pyannote 3.1 or Nemotron 3), fp16, and beam search settings.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
