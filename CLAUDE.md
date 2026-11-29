# CLAUDE.md

Benchmark of open-source target-speaker extraction / gating models for a real-time Whisper ASR pipeline.
Input list: `target_user_extraction_models.xlsx` (read-only; ignore the Status and My notes columns).

## Identity and README footer
- Git identity and the Prepared By block: see CLAUDE.local.md. Never copy anything else from it.
- Every README ends with the Prepared By block, copied exactly.
- No AI trailers or footers in commits (Co-Authored-By, Generated with, Claude-Session, ...).

## GPU and secrets
- Never hardcode GPU ids. Use the CUDA_VISIBLE_DEVICES from the shell; warn if unset.
- Every script takes `--device cuda|cpu` (default: cuda if available).
- Tokens (HF_TOKEN, ...) come only from the environment. Never write them to files.
- Committed files: no hostnames, usernames, absolute home paths, IPs, or tokens.
- Machine-specific GPU sharing steps: see CLAUDE.local.md.

## Layout
- `common/`: pip package `tsebench_common` (audio I/O, timing, memory, results.json schema).
- `eval/`: shared scoring env (faster-whisper, jiwer, SI-SDR, EER).
- `scripts/`: build_testset.py, score.py, collect_results.py.
- `models/<slug>/`: one folder per xlsx row, own `.venv`, files:
  README.md, setup.sh, requirements.txt, run.py, benchmark.py, results/results.json, results/results.md.
- `data/`, `cache/`, weights, audio: never committed.

## Measurement protocol
- 1 warm-up, then median of 3 timed runs. RTF = proc time / audio time; RTFx = 1/RTF.
- Streaming: model's own chunk size; record algorithmic latency, per-chunk compute (mean/p50/p95/max),
  first-output latency, real-time OK = p95 chunk compute < chunk duration.
- Also: load time, params (measured, or "(card)"), disk size, peak GPU mem, peak RAM, precision, CPU threads.
- Quality by approach (extract / gate / separate+pick / TS-ASR / embedding / VAD): see README.
- Fixed Whisper reference for all WER: see README.
- Never fabricate numbers. Unmeasured = "not measured" + reason.

## Per-model loop
1. Check the official repo/model card for current install steps.
2. Very large (~1B+ params, >16 GB VRAM, >10 GB download, big generative): stop and ask the user first.
3. Create folder files, setup.sh, install, run one sample, benchmark, `scripts/score.py`.
4. Write README (template in the parent README "How to add a model").
5. `python scripts/collect_results.py`, then commit only that folder + README.md + results/summary.csv.
   Message: `Add <model>: setup, run, benchmark` or `Document <model>: blocked - <reason>`.
   Folder names have no number prefix; run order lives in models/plan.json and the README `#` column.
6. About 3 serious attempts per model, then document as blocked and move on.

## Docs style
Simple words, short sentences. Copy-paste-ready commands. ASCII diagrams.
