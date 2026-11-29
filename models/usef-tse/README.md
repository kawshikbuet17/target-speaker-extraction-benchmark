# USEF-TSE (USEF-TFGridNet)

Universal Speaker Embedding Free TSE: a TF-GridNet extractor that cross-attends directly to the enrollment audio, with no separate speaker-embedding model. Tested: the USEF-TFGridNet checkpoint trained on WHAM! (noisy 2-speaker, 8 kHz).
Approach: extract.
- Source: https://github.com/ZBang/USEF-TSE (commit `bdaeb36`), checkpoints: https://huggingface.co/ZBang/USEF-TSE
- License: **CC BY-NC 4.0** (commercial use: no)
- Params: 15,641,885 (measured)

## Requirements
GPU recommended (RTF 0.8 on a T4). Python 3.10. Checkpoint 188 MB (WHAM! folder). The model runs at 8 kHz.

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output out.wav --device cuda
```

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/                 # --variant wham! (default) | whamr! | wsj0-2mix
python ../../scripts/score.py --model-dir .
```

## Results
Test set `tsebench-v1`. Tesla T4, fp32. Offline, 8 s windows with 1 s crossfade.

| Metric | Value |
|---|---|
| RTF (median of 3) | 0.804 (RTFx 1.2) |
| Algorithmic latency | 8 s (processing window; offline model) |
| Load time | 2.32 s |
| Peak GPU memory | 2,896 MB |
| Peak RAM | 1,076 MB |

| Quality | Raw | USEF-TFGridNet |
|---|---|---|
| WER synthetic (corpus / median item) | 31.3% / 5.0% | **11.3% / 2.8%** |
| SI-SDRi synthetic (0 / 5 / 10 dB SIR) | – | +1.0 dB (+5.7 / +1.2 / −4.0) |
| WER Krisp (corpus / median item) | 26.5% / 17.1% | 29.2% / 28.5% |
| Leaked words / min (Krisp) | 42.0 | 2.1 |

Reference: the clean target gives 2.2% WER on the synthetic set.

## Notes
- It is the best synthetic WER of any row so far: overlapped equal-level speakers, the hardest case for gates. The median item (2.8%) is close to clean speech.
- SI-SDRi understates it. The output is band-limited to 4 kHz, so against the 16 kHz clean reference the missing high band counts as error, most of all at high SIR where the mixture is already good. WER is the better measure here.
- On Krisp it removes background speech (2.1 leaked words per minute) but also hurts the target: median WER goes up from 17% to 29%. These are 32 kHz headset recordings with real rooms, so likely a domain gap from WHAM! (synthetic 8 kHz). The WHAMR! checkpoint (reverb) was not tried.
- It is heavy (RTF 0.8) and offline, not a real-time option as is.
- Not tested: WHAMR! and wsj0-2mix checkpoints, USEF-SepFormer, and USEF-Laura (generative LM stage; "ask first").

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
