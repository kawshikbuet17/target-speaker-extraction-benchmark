# ClearerVoice-Studio TSE (audio-only SpEx+)

Alibaba's ClearerVoice-Studio has one audio-only target-speaker model: SpEx+ trained on WSJ0-2mix (8 kHz, non-causal). The other TSE models need face, lip, gesture or EEG input, so they can't be used here.
Approach: extract (offline).

- Source: https://github.com/modelscope/ClearerVoice-Studio (`train/target_speaker_extraction`, commit `6b3774d`), weights https://huggingface.co/alibabasglab/log_wsj0-2mix_speech_SpEx-plus_2spk
- License: Apache-2.0 (repo and HF card) (commercial use: yes)
- Params (measured): 11,138,734. The plan's ~55M estimate was wrong.

## Requirements
GPU or CPU. Python 3.10, torch 2.5.1. Checkpoint: the HF download (`last_best_checkpoint.pt`). `setup.sh` clones the repo into `repo/` for the model code.

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output target.wav --device cuda
```

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/
python benchmark.py --testset ../../data --device cpu --threads 1 --limit 1 --out results/cpu/ --outputs outputs_cpu/
python ../../scripts/score.py --model-dir .
```

## Results
Test set `tsebench-v1`. Whole file in one pass. 16 kHz in → 8 kHz model → 16 kHz out.

| Metric | Raw mixture | SpEx+ |
|---|---|---|
| SI-SDRi (synthetic) | – | −4.0 dB (SIR 0: +4.2, SIR 5: −3.2, SIR 10: −13.0) |
| WER synthetic (corpus / median item) | 31.3% / 5.0% | 39.8% / 12.6% |
| WER Krisp (corpus / median item) | 26.5% / 17.1% | 88.1% / 94.6% |
| Leaked words / min (Krisp) | 42.0 | 54.9 |

| Speed | Value |
|---|---|
| RTF T4 (median of 3, 195.8 s) | 0.016 (RTFx 60.7) |
| RTF CPU, 1 thread (1 file, 22.5 s) | 0.84 |
| Algorithmic latency | whole file (non-causal) |
| Load time | 1.46 s |
| Peak GPU memory | 2,486 MB |
| Peak RAM | 894 MB (GPU run) |

## Notes
- Not usable here. It works on some synthetic mixtures (10 of 24 gain more than 3 dB) but fails on 9 of 24 (worse than −3 dB), and it destroys the Krisp audio (WER 88%).
- This is a domain problem, not a wiring bug. On syn_022, feeding the **clean target alone** with its own enrollment gives −33.9 dB: the model doesn't recognize the speaker. On syn_009 it works (+12.4 dB), and an interferer clip as the cue steers it to that interferer (+7.2 dB). The model was trained only on clean WSJ0-2mix (101 speakers, 2 talkers, no noise).
- It fails more at high SIR, where the target is louder. That fits wrong-speaker picks: suppressing a dominant target costs a lot of SI-SDR.
- The model output has an arbitrary scale (peaks around 10⁵), so it is rescaled to the mixture RMS and peak-limited before saving.
- 4 s windows (the training length) did worse than whole-file on 6 test items (0.4–2.5 dB), so whole-file is used.
- The 8 kHz output also drops everything above 4 kHz, as the xlsx notes.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
