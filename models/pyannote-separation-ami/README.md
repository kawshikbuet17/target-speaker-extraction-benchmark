# pyannote speech-separation-ami-1.0 (PixIT / ToTaToNet)

pyannote's joint diarization + separation pipeline. ToTaToNet (WavLM-large features) looks at 5 s windows, outputs both speaker activity and one separated waveform per speaker, and a SpeechBrain ECAPA clusters the speakers over the whole file. Trained on real AMI meetings.
Approach: separate + pick (main) and gate (second view of the same run).

```
mix.wav -> ToTaToNet (5 s windows) + ECAPA clustering -> diarization + one source per speaker
  separate + pick: score.py picks the source closest to the enrollment (shared ECAPA)
  gate:            the speaker whose source is closest to the enrollment -> keep its diarized segments
```

- Source: https://huggingface.co/pyannote/speech-separation-ami-1.0 (pipeline) + https://huggingface.co/pyannote/separation-ami-1.0 (model)
- License: MIT. Gated with auto-approval (accept the conditions on both pages, then use an HF token). Commercial use: yes.
- Params (measured): 341,416,962 (ToTaToNet 319,266,050 incl. WavLM-large + SpeechBrain ECAPA 22,150,912)

## Requirements
GPU (3.7 GB peak here). Python 3.10, `pyannote.audio[separation]==3.3.2`, torch 2.5.1, `transformers<4.50` and `speechbrain<1.1` (newer versions break with this pyannote and torch), `setuptools<70`. Downloads 3.9 GB (separation model 1.2 GB + `microsoft/wavlm-large` 2.4 GB + ECAPA).
```bash
export HF_TOKEN=<your read token>     # after accepting both model pages
```

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output-dir sources/ --device cuda     # sources + target pick
```

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/      # writes outputs/<id>_s<k>.wav and outputs_gate/<id>.json
python ../../scripts/score.py --model-dir .
python ../../scripts/score.py --model-dir . --outputs outputs_gate --results results/gate
```

## Results
Test set `tsebench-v1`. Tesla T4, fp32. Raw mixture: WER 31.3% synthetic (median item 5.0%), 26.5% Krisp (median 17.1%), 42.0 leaked words/min.

| Metric | Separate + pick | Gate (enrollment pick on sources) |
|---|---|---|
| SI-SDRi (synthetic) | −11.2 dB | −0.7 dB |
| Target frames F1 synthetic / Krisp | – | 0.801 / 0.953 |
| WER synthetic (corpus / median item) | 137.5% / 86.1% | 27.2% / 23.2% |
| WER Krisp (corpus / median item) | 26.0% / 19.1% | **10.5% / 5.4%** |
| Leaked words / min (Krisp) | 10.1 | 9.8 |
| Pick agrees with the SI-SDR oracle | 83% | – |

| Speed (T4, throttled) | Value |
|---|---|
| RTF (median of 3) | 0.504 (RTFx 2.0) |
| Algorithmic latency | whole file (5 s windows + global clustering) |
| SM clock median (max) / max temp / time throttled | 480 (1,590) MHz / 85 °C / 75% |
| Load time | 6.8 s |
| Peak GPU memory / peak RAM | 3,660 MB / 5.8 GB |

## Notes
- The separated waveforms are not usable for ASR on this test set. Even when the right source is picked (83% of files agree with the oracle), the source is badly distorted (SI-SDRi −11 dB, synthetic WER above 100%). The model was trained on real AMI meetings, which are quite different from our LibriSpeech mixtures.
- Its **diarization** is the useful part. Used as a gate it reaches Krisp 10.5% (median 5.4%), close to Sortformer v2.1 (10.1%) but behind pyannote 3.1 (6.5%) and NeMo cascaded (6.1%). It is weaker on synthetic overlap.
- Speaker counts vary a lot: 14 of 34 files came out as a single speaker, others up to 4.
- Two fixes in `sep_lib.py`. (1) Some files return fewer source channels than diarization labels; only the paired ones are used. (2) pyannote.audio 3.3.2's leakage-removal step crashes with `np.concatenate([])` when a speaker has no silent gap; the lib gives that module a numpy whose empty concatenate returns an empty index array, which is the intended "nothing to zero out".
- pyannote.audio 3.x keeps its downloads in `PYANNOTE_CACHE` (default `~/.cache/torch/pyannote`), not the HF cache. `setup_caches()` now points it to `../../cache/pyannote`.
- Not tested: `leakage_removal` off, and tuned clustering.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
