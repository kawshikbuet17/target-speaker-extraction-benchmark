# Target-Speaker Extraction Benchmark

The goal is to keep only the enrolled user's speech in a real-time Whisper ASR pipeline and drop other voices.
This repo runs every open-source candidate from `target_user_extraction_models.xlsx` on one shared test set.
Each model is timed the same way and scored the same way, so the numbers can be compared.
Each model has its own folder, its own environment, and a README.

## Layout

```
README.md                    this file: overview, results, blockers
CLAUDE.md                    working rules for this repo
target_user_extraction_models.xlsx   input list (read-only)
common/                      pip package tsebench_common: audio I/O, timing, memory, results.json schema
eval/                        shared scoring env (faster-whisper, jiwer, SpeechBrain ECAPA)
scripts/build_testset.py     builds data/ (fixed seed)
scripts/score.py             scores one model's outputs -> results.json "quality"
scripts/collect_results.py   builds results/summary.csv and the tables below
models/plan.json             execution order and folder names
models/NN_slug/              one folder per xlsx row (own .venv, gitignored)
results/summary.csv          one row per model
data/, cache/                test set and model caches (gitignored)
```

How one model is measured:

```
 data/manifest.json ──► models/NN/benchmark.py ──► outputs/ (wav | json | npz | txt)
                              │                          │
                              ▼                          ▼
                      results/results.json ◄── scripts/score.py (eval env, Whisper)
                              │
                              ▼
                  scripts/collect_results.py ──► README tables + results/summary.csv
```

## Quick start

All commands start in the repo root. Choose the GPU in your shell. Scripts never hardcode one.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0          # your GPU id
# export HF_TOKEN=...                  # only needed for gated models (pyannote, ...)

# 1. shared eval env
bash eval/setup.sh

# 2. test set (downloads LibriSpeech test-clean ~350 MB and 10 Krisp files)
eval/.venv/bin/python scripts/build_testset.py --out data

# 3. run one model
cd models/01_silero-vad
bash setup.sh
source .venv/bin/activate
python benchmark.py --testset ../../data --out results/
python ../../scripts/score.py --model-dir .
cd ../.. && eval/.venv/bin/python scripts/collect_results.py
```

Hugging Face and torch caches go to `cache/` in the repo (gitignored). Tokens are read only from `HF_TOKEN`.

## Test set (`tsebench-v1`)

Built by `scripts/build_testset.py` with seed 0. All audio is 16 kHz mono.

| Part | What | Size |
|---|---|---|
| synthetic | LibriSpeech test-clean target + 1 or 2 other speakers at SIR 0 / 5 / 10 dB, pink noise at 20–30 dB SNR. Each mixture is 10–30 s and has interferer-only stretches. Comes with a 3–5 s enrollment clip (a different utterance of the target), the clean target, its transcript, and 10 ms activity frames | 24 mixtures, 6.9 min |
| real | [Krisp Voice Isolation Benchmark](https://huggingface.co/datasets/Krisp-AI/VoiceIsolation-Benchmark-Dataset) (CC-BY-NC-4.0, eval only): 4 work + 4 call center + 2 phone calls. Enrollment = the first ≤5 s of the first primary-only segment. Scoring starts after that segment. Phone calls are one long segment, so the whole file is scored there | 10 files, 9.9 min |
| embed | 160 clean crops (40 speakers × 4, 3–8 s) and 12,720 trials (240 target) | for EER |

- Activity truth (synthetic) comes from an energy detector on each clean source. No model is used, so no VAD gets an advantage.
- Activity truth (real) comes from Krisp's segment labels: target = primary + mix.
- Timing subset: 6 synthetic mixtures + 2 Krisp files (`"timing": true` in the manifest).
- AMI is not included yet (optional).

## Measurement protocol

- Quality pass: every item runs once. The first call is the warm-up.
- Timing: the timing subset runs 3 times and the median pass time is reported. RTF = processing time / audio time (lower is better). RTFx = 1 / RTF.
- Streaming models get audio in their own chunk size. Recorded: algorithmic latency (chunk + lookahead), per-chunk compute (mean / p50 / p95 / max), and first-output latency. Real-time OK means p95 chunk compute < chunk duration.
- Also recorded: load time, params (counted from the loaded model, or "(card)"), disk size, peak GPU memory (NVML, above the idle baseline), peak RAM (RSS), precision, and CPU threads.
- The benchmark GPU is otherwise empty during timed runs.

Quality by approach:

| Approach | Metrics |
|---|---|
| Extract / enhance | SI-SDR, SI-SDRi (synthetic); Whisper WER raw → processed; background words leaked per minute in Krisp secondary-only segments |
| Separate + pick | pick the stream with the highest cosine to the enrollment (SpeechBrain `spkrec-ecapa-voxceleb` for all models), then score as Extract; also pick agreement with the SI-SDR oracle |
| Gate (diarization, VAD + verification) | target frame precision / recall / F1 (10 ms); WER on gated audio (mixture × mask); leaked words. Sortformer-style models: enrollment fed first, channel 0 = target, drift rate reported |
| TS-ASR | WER of the target transcript |
| Speaker embedding | EER and minDCF (p_target 0.01) on the trial list; extraction time per second of audio |
| VAD | speech frame F1; per-frame compute time |

## Whisper reference

The same setup is used for every WER number:

| Setting | Value |
|---|---|
| Engine | faster-whisper 1.2.1 (CTranslate2 4.9.1) |
| Model | `large-v3-turbo` |
| Precision | float16 on GPU (int8 on CPU) |
| Decoding | beam 5, temperature 0, language `en`, `condition_on_previous_text=False`, `vad_filter=False`, word timestamps on |
| Normalizer | Whisper `EnglishTextNormalizer` (whisper-normalizer 0.1.15) |
| WER | corpus WER with jiwer 4.0.0 |

Reference points on `tsebench-v1`: clean target 2.2% WER, raw synthetic mixture 31.3%, raw Krisp 26.5%. Raw Krisp leaks 42.0 background words per minute in secondary-only segments.

## Model overview

This is the execution plan, in order: small to big by params. "Ask first" (very large) rows come next, then docs-only rows.
Params marked "(sheet)" come from the xlsx and are replaced by measured values after a run.

<!-- OVERVIEW:BEGIN -->
| # | Model | Approach | Params | Real-time? | License (commercial?) | Maintainer | Source | Folder | Status |
|---|---|---|---|---|---|---|---|---|---|
| 01 | Silero VAD v6 | VAD | ~2 MB (sheet) | Yes | MIT (yes) | Silero | [link](https://github.com/snakers4/silero-vad) | models/01_silero-vad/ | planned |
| 02 | TEN-VAD | VAD | Small (sheet) | Yes | Apache-2.0 + non-compete clause (unclear) | Agora (TEN framework) | [link](https://github.com/TEN-framework/ten-vad) | models/02_ten-vad/ | planned |
| 03 | FireRedVAD | VAD | Small (sheet) | Yes | Check repo (unclear) | FireRedTeam (Xiaohongshu) | [link](https://github.com/FireRedTeam/FireRedVAD) | models/03_fireredvad/ | planned |
| 04 | TIGER | Separate + pick | <1M (speech); 4.22M (DnR variant) (sheet) | Not stated | Apache-2.0 (yes) | Tsinghua (Kai Li et al.) | [link](https://huggingface.co/JusperLee/TIGER-speech) | models/04_tiger/ | planned |
| 05 | ReDimNet2 (B0–B6) | Speaker embedding | 1.1M–12.3M (sheet) | — | MIT (yes) | PalabraAI | [link](https://huggingface.co/PalabraAI/redimnet2) | models/05_redimnet2/ | planned |
| 06 | tse-conv-tasnet-48k | Extract | 1.45M (sheet) | Yes | Check card (unclear) | penta2himajin (mellonella project) | [link](https://huggingface.co/penta2himajin/tse-conv-tasnet-48k) | models/06_tse-conv-tasnet-48k/ | planned |
| 07 | pyannote segmentation-3.0 | Gate (component) | 1.47M (sheet) | Via diart (rolling windows) | MIT (gated) (yes) | pyannote | [link](https://huggingface.co/pyannote/segmentation-3.0) | models/07_pyannote-segmentation-3/ | planned |
| 08 | DeepFilterNet3 | Noise suppression (baseline) | — (sheet) | Yes | MIT / Apache-2.0 (yes) | Hendrik Schröter | [link](https://github.com/Rikorose/DeepFilterNet) | models/08_deepfilternet3/ | planned |
| 09 | Hush | Extract (no enrollment) | ~8 MB model (DeepFilterNet-based) (sheet) | Yes | Apache-2.0 (yes) | Weya AI | [link](https://huggingface.co/weya-ai/hush) | models/09_hush/ | planned |
| 10 | 3D-Speaker CAM++ / ERes2Net-base / ERes2NetV2 | Speaker embedding | 7.2M / 6.61M / 17.8M (sheet) | — | Apache-2.0 (yes) | Alibaba | [link](https://github.com/modelscope/3D-Speaker) | models/10_3dspeaker-campp-eres2net/ | planned |
| 11 | WeSpeaker ResNet34-LM (pyannote) | Speaker embedding | ~6.6M (sheet) | — | CC-BY-4.0 (gated) (yes) | pyannote / WeNet | [link](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM) | models/11_wespeaker-resnet34-lm/ | planned |
| 12 | VAD + speaker-verification gate (DIY) | Gate | VAD ~2 MB + embedding 1–27M (sheet) | Yes | Depends on parts (yes) | — | [link](https://github.com/snakers4/silero-vad) | models/12_vad-verification-gate/ | planned |
| 13 | diarize (PyPI) | Gate (offline 2nd pass) | Silero VAD + WeSpeaker embedding (sheet) | No (CPU-only) | Apache-2.0 (yes) | Community | [link](https://pypi.org/project/diarize/) | models/13_diarize-pypi/ | planned |
| 14 | diart + speaker verification | Gate | Seg 1.47M + embedding (e.g. TitaNet-L 23M) (sheet) | Yes | MIT (code) + each model's license (yes) | Juan Coria; P. Burke (2026 paper) | [link](https://github.com/juanmc2005/diart) | models/14_diart-verification/ | planned |
| 15 | pyannote speaker-diarization-3.1 | Gate (offline 2nd pass) | ~8M (segmentation-3.0 1.47M + ResNet34 ~6.6M) (sheet) | No | MIT (gated) (yes) | pyannote | [link](https://huggingface.co/pyannote/speaker-diarization-3.1) | models/15_pyannote-diarization-3.1/ | planned |
| 16 | pyannote speaker-diarization-community-1 | Gate (offline 2nd pass) | ~8M (segmentation + WeSpeaker ResNet34) (sheet) | No | CC-BY-4.0 (gated) (yes) | pyannote / pyannoteAI | [link](https://huggingface.co/pyannote/speaker-diarization-community-1) | models/16_pyannote-community-1/ | planned |
| 17 | sherpa-onnx speaker diarization | Gate (offline 2nd pass) | ~8M (segmentation-3.0 + 3D-Speaker / NeMo embedding) (sheet) | No (offline API) | Apache-2.0 (yes) | k2-fsa (Next-gen Kaldi) | [link](https://github.com/k2-fsa/sherpa-onnx) | models/17_sherpa-onnx-diarization/ | planned |
| 18 | 3D-Speaker diarization pipeline | Gate (offline 2nd pass) | CAM++ ~7.2M + VAD (sheet) | No | Apache-2.0 (yes) | Alibaba | [link](https://github.com/modelscope/3D-Speaker) | models/18_3dspeaker-diarization/ | planned |
| 19 | WhisperX | Gate (offline 2nd pass) | Diarization ≈8M (pyannote) + Whisper (sheet) | No | BSD-2-Clause (yes) | Max Bain | [link](https://github.com/m-bain/whisperX) | models/19_whisperx/ | planned |
| 20 | Senko | Gate (offline 2nd pass) | ~9M (CAM++ 7.2M + segmentation-3.0 VAD) (sheet) | No (very fast) | MIT (yes) | narcotic-sh | [link](https://github.com/narcotic-sh/senko) | models/20_senko/ | planned |
| 21 | LS-EEND | Gate | ~10M (estimate) (sheet) | Yes (frame-wise) | Check repo (unclear) | Westlake Univ. (Di Liang, Xiaofei Li) | [link](https://github.com/Audio-WestlakeU/FS-EEND) | models/21_ls-eend/ | planned |
| 22 | TD-SpeakerBeam (ESPnet pretrained) | Extract | Not stated (sheet) | No (non-causal config) | CC-BY-4.0 (yes) | Wangyou Zhang (ESPnet) | [link](https://huggingface.co/wyz/td_speakerbeam_with_rawnet3_on_wsj0_2mix) | models/22_td-speakerbeam-espnet/ | planned |
| 23 | ReDimNet2+ | Speaker embedding | ~12.3M (B6 backbone) (sheet) | — | Apache-2.0 (yes) | lab260 | [link](https://huggingface.co/lab260/redimnet2-plus) | models/23_redimnet2-plus/ | planned |
| 24 | voiceprint-focus x16 | Extract | ~17M (est. from 65.5 MiB ONNX) (sheet) | Yes | Code Apache-2.0; weights Research Use Only (no) | Ximo0519 (community) | [link](https://github.com/Ximo0519/voiceprint-focus) | models/24_voiceprint-focus/ | planned |
| 25 | SpeechBrain ECAPA-TDNN | Speaker embedding | ~20M (sheet) | — | Apache-2.0 (yes) | SpeechBrain | [link](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | models/25_speechbrain-ecapa/ | planned |
| 26 | USEF-TSE / USEF-Laura-TSE | Extract | Not stated (TF-GridNet front-end) (sheet) | No | Check repo (unclear) | Bang Zeng & Ming Li (DKU) | [link](https://github.com/ZBang/USEF-TSE) | models/26_usef-tse/ | planned (Laura variant: ask first) |
| 27 | TitaNet-Large | Speaker embedding | 23M (sheet) | — | CC-BY-4.0 (yes) | NVIDIA | [link](https://huggingface.co/nvidia/speakerverification_en_titanet_large) | models/27_titanet-large/ | planned |
| 28 | SUPlime | Gate (offline 2nd pass) | Segmentation + SimAM-ResNet34 (~25M) (sheet) | No | CC BY-NC 4.0 weights; MIT code (no) | Re:WayAI | [link](https://huggingface.co/rewayai/suplime) | models/28_suplime/ | planned |
| 29 | WeSpeaker SimAM-ResNet34 / ResNet100 (VoxBlink2) | Speaker embedding | 25.2M / 50.2M (sheet) | — | Check VoxBlink2 data terms (unclear) | WeNet | [link](https://github.com/wenet-e2e/wespeaker) | models/29_wespeaker-simam-resnet/ | planned |
| 30 | DiariZen | Gate (offline 2nd pass) | Large-s80 ≈ 69M; Base-s80 ≈ 25M (sheet) | No | MIT code; CC BY-NC 4.0 weights (no) | BUT Speech@FIT | [link](https://github.com/BUTSpeechFIT/DiariZen) | models/30_diarizen/ | planned |
| 31 | VoxLock | Extract | 27M (sheet) | Yes | Apache-2.0 (yes) | Arbaz Siddiqui (community) | [link](https://github.com/arbazsiddiqui/voxlock) | models/31_voxlock/ | planned |
| 32 | ECAPA2 | Speaker embedding | 27.1M (sheet) | — | CC-BY-NC-4.0 (no) | Jenthe Thienpondt (Ghent Univ.) | [link](https://huggingface.co/Jenthe/ECAPA2) | models/32_ecapa2/ | planned |
| 33 | NeMo cascaded diarizer (TitaNet + MSDD) | Gate (offline 2nd pass) | TitaNet-L 23M + MSDD + VAD (sheet) | No | Apache-2.0 code; TitaNet CC-BY-4.0 (yes) | NVIDIA | [link](https://docs.nvidia.com/nemo/speech/latest/asr/speaker_diarization/models.html) | models/33_nemo-cascaded-diarizer/ | planned |
| 34 | ClearerVoice-Studio TSE | Extract | Not stated (sheet) | No | Apache-2.0 (verify per model) (unclear) | Alibaba (Tongyi) | [link](https://github.com/modelscope/ClearerVoice-Studio) | models/34_clearervoice-tse/ | planned |
| 35 | pyannote speech-separation-ami-1.0 (PixIT / ToTaToNet) | Separate + pick | Not stated (WavLM-based) (sheet) | No (5 s chunks) | MIT (gated) (yes) | Joonas Kalda / pyannote | [link](https://huggingface.co/pyannote/speech-separation-ami-1.0) | models/35_pyannote-separation-ami/ | planned |
| 36 | Nemotron 3 Diarization + enrollment prefeed | Gate | 99.2M (sheet) | Yes | OpenMDW-1.1 (commercial OK) (yes) | NVIDIA | [link](https://huggingface.co/nvidia/Nemotron-3-Diarization) | models/36_nemotron3-diarization/ | planned |
| 37 | Streaming Sortformer 4spk v2.1 + enrollment prefeed | Gate | 117M (sheet) | Yes | NVIDIA Open Model License (yes) | NVIDIA | [link](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) | models/37_sortformer-4spk-v2.1/ | planned |
| 38 | Audar-Diarization-V1 | Gate | 117.7M (sheet) | Yes | AudarAI Community License v1.0 (limited commercial; enterprise license for large-scale / MaaS) (unclear) | Audar AI (community fine-tune) | [link](https://huggingface.co/audarai/Audar-Diarization-V1) | models/38_audar-diarization-v1/ | planned |
| 39 | Ultra-Sortformer 8spk | Gate | ~117M (sheet) | Yes | Apache-2.0 on fine-tune; NVIDIA OML on base (unclear) | devsy0117 / mago-ai (community) | [link](https://huggingface.co/mago-ai/ultra_diar_streaming_sortformer_8spk_v1) | models/39_ultra-sortformer-8spk/ | planned |
| 40 | G-STAR Streaming Sortformer 8spk v0 | Gate | ~117M (sheet) | Yes | Not stated (base: NVIDIA OML) (unclear) | G-STAR-SA-ASR (community) | [link](https://huggingface.co/G-STAR-SA-ASR/gstar_streaming_sortformer_8spk_v0) | models/40_gstar-sortformer-8spk/ | planned |
| 41 | WhisperLiveKit | Gate (framework) | Diarizer: Sortformer ~117M or diart (Whisper not counted) (sheet) | Yes | MIT (WLK code); SimulStreaming backend dual-licensed (yes) | Quentin Fuxa | [link](https://github.com/QuentinFuxa/WhisperLiveKit) | models/41_whisperlivekit/ | planned |
| 42 | multitalker-parakeet-streaming-0.6b-v1 | TS-ASR | 0.6B (sheet) | Yes | Check card (unclear) | NVIDIA | [link](https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1) | models/42_multitalker-parakeet-0.6b/ | planned |
| 43 | DiCoW v3.3 | TS-ASR | 0.9B (sheet) | No (30 s windows) | CC-BY-4.0 weights; Apache-2.0 code (yes) | BUT Speech@FIT | [link](https://huggingface.co/BUT-FIT/DiCoW_v3_3) | models/43_dicow-v3.3/ | ask first |
| 44 | SE-DiCoW | TS-ASR | ~1B (sheet) | No | CC-BY-4.0 (verify) (unclear) | BUT Speech@FIT | [link](https://huggingface.co/BUT-FIT/SE-DiCoW) | models/44_se-dicow/ | ask first |
| 45 | SoloSpeech | Extract | Not stated (sheet) | No | Check repo (unclear) | Helin Wang et al. | [link](https://github.com/WangHelin1997/SoloSpeech) | models/45_solospeech/ | ask first |
| 46 | AuK | Extract (generative foundation model) | Not stated (sheet) | No | Check repo (unclear) | Tencent Hunyuan | [link](https://github.com/Tencent-Hunyuan/AuK) | models/46_auk/ | ask first |
| 47 | SAM-Audio | Separate (text/visual/span prompts) | 1.93B (base-tv) / 3.72B (large-tv) (sheet) | No | SAM License (commercial OK, use restrictions) (yes) | Meta FAIR | [link](https://huggingface.co/facebook/sam-audio-large-tv) | models/47_sam-audio/ | ask first |
| 48 | REAL-TSE causal baselines (spk_emb_causal_100, tfmap_context_causal_100) | Extract | ~27M (BSRNN) (sheet) | Yes (≤100 ms rule) | WeSep code Apache-2.0; checkpoint license unclear (unclear) | REAL-TSE / WeSep authors | [link](https://github.com/REAL-TSE/wesep-real-tse) | models/48_real-tse-causal/ | docs-only |
| 49 | WeSep toolkit | Extract (toolkit) | BSRNN / SpEx+ / others (sheet) | Causal recipes | Apache-2.0 (yes) | WeNet community | [link](https://github.com/wenet-e2e/WeSep) | models/49_wesep-toolkit/ | docs-only |
| 50 | SpeakerBeam (BUT, Asteroid) | Extract (train yourself) | — (sheet) | Causal possible | Check repo (unclear) | BUT / NTT authors | [link](https://github.com/butspeechfit/speakerbeam) | models/50_speakerbeam-but/ | docs-only |
| 51 | TS-SUPERB | Toolkit | — (sheet) | — | Check repo (unclear) | BUT Speech@FIT | [link](https://github.com/BUTSpeechFIT/TS_SUPERB) | models/51_ts-superb/ | docs-only |
| 52 | Legacy TSE research code (SpEx+, WASE, LiMuSE, speaker_extraction, UniversalSpeakerExtraction) | Extract (research) | — (sheet) | No | Check each repo (unclear) | Various | [link](https://github.com/gemengtju/SpEx_Plus) | models/52_legacy-tse-code/ | docs-only |
| 53 | Personal VAD / HyWA PVAD | Gate (frame-level) | ~130K (PVAD paper) (sheet) | Yes (paper) | Paper only; Google holds a patent on PVAD 2.0 (no) | Google; HyWA authors | [link](https://arxiv.org/abs/1908.04284) | models/53_personal-vad/ | docs-only |
| 54 | Asymmetric CFG TS-ASR (enrollment-conditioned Whisper) | TS-ASR (paper) | — (sheet) | — | Paper (unclear) | — | [link](https://arxiv.org/abs/2609.30476) | models/54_asymmetric-cfg-ts-asr/ | docs-only |
| 55 | FluidAudio | Gate | Sortformer 117M / LS-EEND ~10M (sheet) | Yes | Apache-2.0 (SDK) (yes) | FluidInference | [link](https://github.com/FluidInference/FluidAudio) | models/55_fluidaudio/ | docs-only |
| 56 | Falcon | Extract (audio + video) | Not stated (sheet) | Yes (causal) | Check repo (unclear) | Kai Li et al. (NeurIPS 2026) | [link](https://github.com/JusperLee/Falcon) | models/56_falcon/ | docs-only |
| 57 | DAVE | Extract (audio + video) | TIGER-M backbone 2.56M (sheet) | No | Check repo (unclear) | TaurenMountain | [link](https://huggingface.co/TaurenMountain/DAVE) | models/57_dave/ | docs-only |
| 58 | Tap2Listen | Extract (audio + video) | Not stated (sheet) | Yes (paper) | Paper (unclear) | Hansol Park et al. | [link](https://arxiv.org/abs/2610.36643) | models/58_tap2listen/ | docs-only |
<!-- OVERVIEW:END -->

## Benchmark results

<!-- RESULTS:BEGIN -->
GPU: none yet. Test set: none yet.

| # | Model | Device | Precision | RTF | Algorithmic latency | p95 chunk compute | Peak GPU mem | Peak RAM | Key quality metric |
|---|---|---|---|---|---|---|---|---|---|
| – | no model has run yet | | | | | | | | |
<!-- RESULTS:END -->

## Blockers

These need something only the repo owner can provide (token, license acceptance, hardware).

<!-- BLOCKERS:BEGIN -->
- none yet
<!-- BLOCKERS:END -->

## How to add a model

1. Add an entry to `models/plan.json` (`nn`, `slug`, `folder`, `xlsx_name`, `status`, `commercial`), and add the row to the xlsx if it is new.
2. Create `models/NN_slug/` with `README.md`, `setup.sh`, `requirements.txt`, `run.py`, `benchmark.py`.
   - `setup.sh` makes `.venv` and installs pinned deps plus `-e ../../common`.
   - `benchmark.py` uses `tsebench_common.bench` (`base_parser`, `run`, `MemoryMonitor`) and writes outputs to `outputs/` in the format for its approach (see `common/tsebench_common/results.py`).
3. Run the benchmark, then `python ../../scripts/score.py --model-dir .`.
4. Run `eval/.venv/bin/python scripts/collect_results.py` from the repo root.
5. Commit the folder, `README.md` and `results/summary.csv`.

Model README template: title and approach line, Source / License / Params, Requirements, Setup, Run, Benchmark, Results, Notes, Prepared By.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
