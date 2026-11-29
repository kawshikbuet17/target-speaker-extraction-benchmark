# pyannote speech-separation-ami-1.0 (PixIT / ToTaToNet)

Joint diarization and separation: one model gives speaker activity and a separated waveform per speaker. Per the xlsx, it handles up to 3 speakers per 5 s chunk, is trained on real AMI meetings, and needs pyannote.audio 3.3.x. For the target user, the plan was: separate, then pick the source closest to the enrollment (separate + pick).
Approach: separate + pick (offline).
- Source: https://huggingface.co/pyannote/speech-separation-ami-1.0 (pipeline) and https://huggingface.co/pyannote/separation-ami-1.0 (model weights)
- License: MIT (commercial use: yes). Both repos are gated with auto-approval.
- Params: not stated on the public page. The xlsx says WavLM-based. The plan estimate (~100M) is a guess. Not measured.

## Status: blocked (gated weights, no access)
With the provided HF token, both repos return HTTP 403 for every file (`config.yaml`, `pytorch_model.bin`). Checked on 2026-11-29. The public API shows `gated: auto`, so access is granted right after the conditions are accepted on the page.

## What would unblock it
Log in to Hugging Face with the token's account and accept the conditions on both pages:
- https://huggingface.co/pyannote/speech-separation-ami-1.0
- https://huggingface.co/pyannote/separation-ami-1.0

Then check:
```bash
curl -s -o /dev/null -w "%{http_code}\n" -H "Authorization: Bearer $HF_TOKEN" \
  https://huggingface.co/pyannote/separation-ami-1.0/resolve/main/pytorch_model.bin    # expect 302 or 200
```
Once access works, the plan is to run it with pyannote.audio 3.3.2 (the same env as `../pyannote-diarization-3.1`), pick the separated source with the shared ECAPA in `scripts/score.py`, and also score its diarization output as a gate.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
