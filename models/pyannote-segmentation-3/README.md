# pyannote segmentation-3.0

Local speaker segmentation model: VAD plus up to 3 speakers in each 10 s window (powerset output). It is the building block inside diart, sherpa-onnx and the pyannote pipelines. Pair it with a speaker embedding to gate on the target user.
Approach: gate (component).
- Source: https://huggingface.co/pyannote/segmentation-3.0
- License: MIT, gated: you must accept the user conditions on Hugging Face (commercial use: yes)
- Params: 1.47M (card)

## Status: blocked (needs HF access)
The model is gated. Without a token the weight download returns HTTP 401 (checked 2026-11-29). `HF_TOKEN` is not set on the benchmark machine.

## What would unblock it
1. Accept the conditions at https://huggingface.co/pyannote/segmentation-3.0 with your HF account.
2. Run `export HF_TOKEN=<read token>` in the shell before running the benchmark.

The same token also unblocks the other gated pyannote rows: speaker-diarization-3.1, speaker-diarization-community-1, speech-separation-ami-1.0, diart's default segmentation, WhisperX diarization, and SUPlime.

Planned test once unblocked: run the model on rolling 10 s windows, assign each local speaker by cosine to the enrollment (fixed embedding), then report target frame F1 and WER on the gated audio.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
