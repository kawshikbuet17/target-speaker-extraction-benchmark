# SoloSpeech (skipped: too slow)

A generative target-speech extractor from JHU: a VAE compresses the audio, a latent diffusion transformer extracts the enrolled speaker, and a Fast-GeCo corrector cleans the result. It generates speech, so it can invent sounds that Whisper then transcribes.
Approach: extract (offline, generative).

```
mix + enroll -> VAE compressor -> latent diffusion extractor (200 DDIM steps, 4 candidates)
             -> pick the candidate closest to the enrollment (ECAPA-TDNN) -> VAE decoder -> Fast-GeCo corrector
```

- Source: https://github.com/WangHelin1997/SoloSpeech (commit `dae8bec`), weights https://huggingface.co/OpenSound/SoloSpeech-models (rev `a20eb37`)
- License: weights CC-BY-NC-SA-4.0 (HF card); the repo README says CC BY-NC 4.0 (commercial use: no)
- Params (measured): 596,325,417 (compressor 49.3M + extractor 474.1M + corrector 65.6M + ECAPA rerank 7.3M)

## Status: skipped (run time)
The full benchmark was **not run**. One file showed that the whole test set (~1,000 s of audio) would take about 5–6 hours of T4 time at the repo's default settings. Owner decision: document the smoke test and skip.

## Smoke test (one file)
syn_009 (11.2 s, 2 interferers), Tesla T4 (thermally throttled, see the parent README), test_v2.py settings:

| Metric | Value |
|---|---|
| SI-SDR, mixture → output | 5.0 dB → **21.4 dB** |
| Processing time | 324.3 s for 11.2 s of audio (**RTF ≈ 29**) |
| Peak GPU memory (torch) | 6.1 GB |
| Load time | 28.2 s |

One file is not a benchmark. The quality looks strong, but the speed rules it out for a real-time pipeline.

## Requirements
CUDA GPU (the corrector is hard-wired to CUDA). Python 3.10, torch 2.4.1, the repo's pinned deps plus `huggingface_hub<0.26` and `setuptools<70`. Download 9.4 GB (+ ECAPA-TDNN for reranking).

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input mix.wav --enroll enroll.wav --output target.wav --device cuda
```

## Notes
- `solo_lib.py` follows the repo's `scripts/test_v2.py` (200 DDIM steps, 4 candidates, ECAPA rerank, one Fast-GeCo step) with two changes. First, the 4 candidates are VAE-decoded one at a time: the batched decode ran out of memory on the T4 (it asked for 9 GB more). Second, inputs longer than 10 s are cut into 10 s windows with a 1 s crossfade, because the repo's long-audio script needs an external diarization-based chunking.
- Not tested: fewer diffusion steps or candidates (faster, likely worse), and the full test set.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
