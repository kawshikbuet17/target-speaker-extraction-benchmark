# TS-SUPERB (BUT Speech@FIT)

Recipes and a benchmark for target-speaker tasks on self-supervised speech models: TSE, personalized speech enhancement, target-speaker ASR and personal VAD. All are conditioned on enrollment speech.
Approach: toolkit.
- Source: https://github.com/BUTSpeechFIT/TS_SUPERB (Apache-2.0, last push 2025-04-02)
- License: Apache-2.0 (commercial use: yes for the code)

## Status: docs-only (no released task models)
The README gives training scripts (`run_{pse/pvad/tse}.sh $UPSTREAM_MODEL_NAME`) and result tables, but no download links for trained TSE / PVAD heads. Without them there is nothing to run here.

## When to use it
It is the easiest path to **train your own personal VAD** (row 53) or TSE head on top of an SSL model (WavLM, HuBERT, …) with your own data.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
