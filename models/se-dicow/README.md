# SE-DiCoW (on DiariZen-Large)

BUT-FIT's Self-Enrolled DiCoW: DiCoW (Whisper large-v3-turbo + diarization masks, row 43) plus a cross-attention "self-enrollment". For each speaker, the 30 s window where that speaker talks alone most is taken from the conversation itself and fed as an extra reference. Diarization and the target choice come from DiariZen-Large plus our enrollment pick (row 30). Our enrollment clip is used only to pick the target.
Approach: target-speaker ASR (offline second pass).

```
mix.wav -> DiariZen-Large -> speakers + enrollment cosine -> target
        -> STNO masks + best 30 s solo window per speaker (self-enrollment) -> SE-DiCoW -> target transcript
```

- Source: https://huggingface.co/BUT-FIT/SE-DiCoW (rev `470fce9`), inference code https://github.com/BUTSpeechFIT/DiCoW (`pipeline.py`, commit `801e213`, self-enrollment branch kept)
- License: Apache-2.0 on the model card (the xlsx said CC-BY-4.0). Commercial use: yes for the model. The DiariZen weights used here are CC BY-NC 4.0.
- Params (measured): 1,101,790,728

## Requirements
GPU (5.6 GB peak here). Python 3.11, transformers 4.55 (`trust_remote_code`; the model code was read before running), torch 2.5.1. Download 4.4 GB. Needs the DiariZen outputs: run `../diarizen/benchmark.py` first.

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

| Metric | Raw Whisper | SE-DiCoW | DiCoW v3.3 (row 43) |
|---|---|---|---|
| WER Krisp (corpus / median item) | 26.5% / 17.1% | 11.8% / 8.5% | **9.7% / 7.9%** |
| WER synthetic (corpus / median item) | 31.3% / 5.0% | **29.4% / 3.1%** | 34.0% / 3.5% |
| Leaked words / min (Krisp) | 42.0 | 5.4 | 4.4 |
| Synthetic files with WER > 100% | – | 5 / 24 | 6 / 24 |

| Speed (T4, throttled) | Value |
|---|---|
| RTF, SE-DiCoW only (median of 3) | 0.652 (RTFx 1.5) |
| RTF of the DiariZen-Large step (row 30) | 0.216 |
| Algorithmic latency | whole file (offline) |
| SM clock median (max) / max temp / time throttled | 390 (1,590) MHz / 85 °C / 83% |
| Load time | 3.5 s |
| Peak GPU memory / peak RAM | 5,626 MB / 5.0 GB |
| Disk | 4,413 MB |

## Notes
- Self-enrollment did not help on Krisp here (11.8% vs 9.7% for DiCoW v3.3). Per Krisp file: 5 ties, SE-DiCoW worse on 4 (krisp_work_211, work_215, call_center_031, call_center_103), better on 1 (work_240). It is slightly better on synthetic overlap (median 3.1%, one fewer catastrophic file).
- The DiCoW repo itself warns that for inputs of 30 s or less, a non-self-enrollment model (DiCoW v3.3) may be better. All synthetic files here are under 30 s.
- The same failure as DiCoW: on 5 synthetic files (syn_004, 007, 014, 020, 023) DiariZen gives two speakers almost the same enrollment cosine, and the transcript picks up another speaker's words (WER > 100%).
- Word times for the leakage metric are spread evenly inside Whisper timestamp segments, so they are approximate.
- Not tested: using our real enrollment clip as the enrollment (instead of self-enrollment), other diarizers, and fp16.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
