# SAM-Audio (base, tested on one file)

Meta FAIR's "Segment Anything" for audio: a flow-matching DiT that isolates a sound given a text description, a video mask, or time spans ("the sound is present from t1 to t2").
Approach: separate (prompted). It has no voice-enrollment input.
- Source: https://huggingface.co/facebook/sam-audio-base-tv (rev `ab0acdd`), code https://github.com/facebookresearch/sam-audio (commit `bb4c699`)
- License: SAM License (commercial use OK, with use restrictions). Gated with manual approval; access was granted on 2026-11-30.
- Params (measured, everything that loads): 3,571,245,384. The DiT is 1.15B; the rest is the span predictor (1.53B), vision encoder (671M), T5 text encoder (110M) and audio codec (108M). The card lists 1.93B for the separation model.

## Status: one-file test only (full run not done)
The full benchmark ran out of GPU memory because another session on this machine was running its own GPU jobs on the T4 (2 processes, about 3.6 GB). They are not Triton containers, so the GPU guard can't stop them. The one-file tests already answered the main question, so the owner decided to document instead of waiting.

## How I tried to give it the enrollment
```
[enroll.wav][0.3 s silence][ mixture ... ]  + span anchor "+" over the enrollment + text "a person speaking"
-> SAM-Audio (fp16, 1 candidate) -> target track -> cut back to the mixture part
```

## One-file results (syn_009, 11.2 s, Tesla T4, fp16)
| Prompt | Output vs user | Output vs interferer | Output vs mixture |
|---|---|---|---|
| Enrollment span + "a person speaking" | **−41.2 dB** (other runs −24.7, −36.2) | **+7.1 dB** | −5.8 dB |
| Text "speech" only | 4.5 dB (the mixture itself: 5.0) | −5.6 dB | +12.7 dB |

- With the enrollment span it isolates the **other** speaker. With text alone it keeps all speech. Either way it can't do enrollment-based target extraction.
- It fits the T4 in fp16 (9.9 GB peak; fp32 does not fit) and runs at 4.3–12.7 s per 11.2 s file.
- Download: 14.7 GB (model 7.7 GB + span predictor 5.8 GB + T5).

## Requirements
GPU with about 10 GB free (fp16). Python 3.11, torch 2.8.0, the sam-audio package at the pinned commit, `HF_TOKEN` with granted access. `sam_lib.py` does not load the rankers (ImageBind / CLAP; only used for multi-candidate reranking) and keeps the video encoder on CPU.

## Setup
```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt && uv pip install --python .venv/bin/python --no-deps -e ../../common
export HF_TOKEN=<your read token>
```

## Run (one file)
```bash
python -c "import sam_lib as S; ..."      # see benchmark.py; extraction is S.Sam('cuda').extract(mix, enroll)
python benchmark.py --testset ../../data --out results/    # full run (needs the T4 free of other jobs)
```

## Notes
- The xlsx already said "not enrollment-based; 33.77% WER in VoxLock's benchmark; listed so you can skip it". The tests here agree.
- Not tested: the large model, video prompts, reranking with the judge, other text descriptions.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
