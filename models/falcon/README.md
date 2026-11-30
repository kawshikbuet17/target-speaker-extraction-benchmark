# Falcon (audio-visual TSE)

A causal audio-visual target speaker extraction model (about 0.5M trainable params) that runs live in video meetings on a laptop. Weights: `JusperLee/Falcon` and `Falcon-Big` on Hugging Face.
Approach: extract (audio + video).
- Source: https://github.com/JusperLee/Falcon (Apache-2.0, active)
- License: Apache-2.0 (commercial use: yes for the code; check the weights' card)

## Status: docs-only (needs video)
Falcon picks the target from their **face / lip video**, not from an enrollment recording. Our test set (LibriSpeech mixtures, Krisp calls) has no video, and our product use case is voice-only. Not run.

## When to use it
If the product ever has a camera on the user (video calls), it is one of the lightest causal AV options.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
