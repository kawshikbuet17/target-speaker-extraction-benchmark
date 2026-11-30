# SAM-Audio (not run)

Meta FAIR's "Segment Anything" for audio: it separates a sound from a mixture given a text, visual or time-span prompt.
Approach: separate (prompted).
- Source: https://huggingface.co/facebook/sam-audio-base-tv (1.93B params, card) and `facebook/sam-audio-large-tv` (3.72B)
- License: SAM License (commercial use OK, with use restrictions; per the xlsx)
- Params: 1.93B / 3.72B (card). Downloads 7.7 GB / 14.9 GB.

## Status: blocked (gated weights, no access)
Both repos are gated with **manual** approval. With the provided HF token, `checkpoint.pt` and `config.json` return HTTP 403 (checked 2026-11-30). The owner approved running the base model, so it can run once access is granted.

## What would unblock it
Request access on https://huggingface.co/facebook/sam-audio-base-tv with the token's account, then check:
```bash
curl -s -o /dev/null -w "%{http_code}\n" -H "Authorization: Bearer $HF_TOKEN" \
  https://huggingface.co/facebook/sam-audio-base-tv/resolve/main/config.json     # expect 200
```

## Notes
- It is not enrollment-based: the prompt is text ("a man speaking"), video, or a time span. The closest fit is a span prompt on the enrollment part, or picking among separated outputs with the shared ECAPA, as in Separate + pick.
- The xlsx notes 33.77% WER in VoxLock's benchmark and "listed so you can skip it".

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
