# voiceprint-focus x16

Real-time streaming target speaker extraction: a causal BSRNN (WeSep-derived) with frame-level TF-map conditioning, fine-tuned on Mandarin (AISHELL-1). It ships as two ONNX models: `enroll.onnx` (voiceprint, 1.45 MiB) and `step.onnx` (32 ms streaming separation, 65.5 MiB), at 16 kHz with win 512 and hop 128.
Approach: extract (streaming).
- Source: https://github.com/Ximo0519/voiceprint-focus (code at commit `a365924`), weights: GitHub release `x16-weights-v1`
- License: code Apache-2.0. **Weights "x16 Research Use Only License" v1.1 (commercial use: no)**
- Params: ~17M (xlsx estimate from the ONNX size; not measured)

## Status: blocked (license; needs the repo owner's decision)
The weights license explicitly forbids this kind of run for a company:
- §1.4: "For the avoidance of doubt, internal evaluation, prototyping, benchmarking, or research conducted by or on behalf of a for-profit entity is treated as Commercial Use under this License."
- §3.2: "You may not use the Model, in whole or in part, for Commercial Use."

This benchmark is for a production ASR pipeline. That is stricter than the CC-BY-NC rows (which forbid commercial *use* but say nothing specific about evaluation), so the model was **not run**. The weights were downloaded once to check their license and checksums (`step.onnx` OK), then deleted.

## What would unblock it
- Confirm that the benchmark is non-commercial research under §1.3 (not on behalf of a for-profit entity), or
- get a commercial license from the author (§5: contact through the project's GitHub Issues).

Ready to test once allowed: the repo's own `backend/engine.py` (`Enroller.encode` + `StreamSession.push` in 32 ms chunks) gives a true streaming run on CPU. Note that it is Mandarin-trained.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
