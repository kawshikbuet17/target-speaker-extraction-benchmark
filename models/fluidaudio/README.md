# FluidAudio

A Swift SDK for on-device audio AI on Apple hardware (CoreML on the Neural Engine): ASR, VAD, TTS and streaming diarization with Sortformer or LS-EEND, including speaker enrollment.
Approach: gate (SDK).
- Source: https://github.com/FluidInference/FluidAudio (Apache-2.0, active)
- License: Apache-2.0 for the SDK (commercial use: yes); each model keeps its own license.

## Status: docs-only (platform)
The README lists only macOS and iOS (Swift 6, CoreML / ANE). This benchmark machine is Linux with NVIDIA GPUs, so it can't run.

## What we know from the other rows
The models it wraps were benchmarked here directly: Streaming Sortformer v2.1 (row 37) and LS-EEND (row 21), both with enrollment prefeed. FluidAudio would mainly change speed and power on Apple devices, not quality.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
