# Legacy TSE code (SpEx+, WASE, LiMuSE, speaker_extraction, USE)

Older research implementations of target speaker extraction, mostly trained on 8 kHz wsj0-2mix.
Approach: extract (research code).
- Main link: https://github.com/gemengtju/SpEx_Plus (MIT, last push 2023-07-06). The others are listed in the xlsx.
- License: per repo. Commercial use: unclear.

## Status: docs-only (reference only)
- SpEx+ (gemengtju): the repo has only a title README; `pretrain_model/` holds a `link.txt` to an external download, not a checkpoint.
- The same architecture was benchmarked through ClearerVoice-Studio's maintained SpEx+ checkpoint (row 34, WSJ0-2mix 8 kHz). It did not generalize: Krisp WER went up to 88%, and on some clean LibriSpeech inputs it suppressed the target itself.
- The other repos are older still and trained on the same kind of data. We expect the same domain problem, so they were not run (not verified).

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
