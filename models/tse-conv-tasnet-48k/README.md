# tse-conv-tasnet-48k

Tiny SpeakerBeam-style target speaker extraction model at 48 kHz, conditioned on SpeechBrain ECAPA embeddings. Part of the mellonella project.
Approach: extract.
- Source (xlsx): https://huggingface.co/penta2himajin/tse-conv-tasnet-48k. Code: https://github.com/penta2himajin/mellonella (commit `1745745`)
- License: unclear (the HF card is gone; mellonella code is Apache-2.0)
- Params: 1.45M (card, as listed in the xlsx; not verified)

## Status: blocked (weights not public)
Checked on 2026-11-29:
- `https://huggingface.co/api/models/penta2himajin/tse-conv-tasnet-48k` returns `401 Invalid username or password`. Hugging Face returns that for private or deleted repos.
- The model is not in the author's public model list. That list has `deepfilternet3-onnx`, `ecapa-tdnn-onnx`, and others, but no TSE model.
- The mellonella GitHub repo has TSE training code (`training/tse/`), an ONNX export script (`scripts/export_tse_onnx.py`) and Rust inference code. It has no releases and no TSE checkpoint. `scripts/download_models.sh` fetches only ECAPA and Silero.

## What would unblock it
- The author makes the HF repo public again, or publishes the ONNX file (for example `tse_prod_48k.onnx`) as a GitHub release.
- Or: train it with `training/tse/` in the mellonella repo. That is a training project, out of scope for this benchmark.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
