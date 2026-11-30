# SpeakerBeam (BUT reference implementation)

The SpeakerBeam reference code from the BUT/NTT Interspeech 2021 tutorial (Asteroid-based, time-domain, 8 kHz Libri2Mix recipe).
Approach: extract (train it yourself).
- Source: https://github.com/butspeechfit/speakerbeam (last push 2021-10-25)
- License: no standard license detected by GitHub (check the repo). Commercial use: unclear.

## Status: docs-only (no pretrained model)
The README only explains how to **train** (`exp/speakerbeam/best_model.pth` is created by training) and evaluate. No checkpoint is published, so there is nothing to benchmark.

## When to use it
As a clean, small reference for training your own TSE model. For a ready model of the same family, see TD-SpeakerBeam in ESPnet (row 22), which was benchmarked (it did not generalize to this test set).

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
