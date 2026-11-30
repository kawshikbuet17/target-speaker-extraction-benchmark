# Personal VAD (PVAD) / HyWA

A frame-level detector of "is the enrolled user speaking now?" A tiny model (about 130K params in the PVAD paper) conditioned on a speaker embedding. It would be the cheapest possible gate in front of Whisper.
Approach: gate (frame-level personal VAD).
- Source: https://arxiv.org/abs/1908.04284 (Google). HyWA is a later variant (see the xlsx link).
- License: no official release. Google holds a patent on PVAD 2.0, so check it before any commercial use.

## Status: docs-only (no weights)
There are no official weights or code to run.

## How to get one
Train your own with TS-SUPERB's personal VAD recipe (row 51). The closest working alternative here is the VAD + speaker-verification gate (row 12), or a streaming diarizer with enrollment prefeed (rows 36–40).

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
