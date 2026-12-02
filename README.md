# Target-Speaker Extraction Benchmark

The goal is to keep only the enrolled user's speech in a real-time Whisper ASR pipeline and drop other voices.
This repo runs every open-source candidate from `target_user_extraction_models.xlsx` on one shared test set.
Each model is timed the same way and scored the same way, so the numbers can be compared.
Each model has its own folder, its own environment, and a README.

**New to speech?** Start with [docs/BASICS.md](docs/BASICS.md), written from a customer care voice agent's point of view. It explains why the bot hears background voices, and what VAD, voiceprints, diarization, gates, target speaker extraction and TS-ASR do about it. It also covers caller enrollment during a call, the latency budget per turn, the metrics, how to choose a model, and how companies (Krisp, Microsoft Teams, Google, Amazon, Soniox, …) use the same ideas.
**Want to try the models live?** See [demo/README.md](demo/README.md): pick a model, talk into the mic, and watch the diarization and a live transcript.

## Layout

```
README.md                    this file: overview, results, blockers
docs/BASICS.md               speech basics for voice agents: concepts, how models work, how to choose
demo/                        live demo UI (mic / file simulation, live diarization + transcript, Benchmark results tab)
demo/bench/<combo>/          soft benchmark results of the diarize + extract combos
CLAUDE.md                    working rules for this repo
target_user_extraction_models.xlsx   input list (read-only)
common/                      pip package tsebench_common: audio I/O, timing, memory, results.json schema
eval/                        shared scoring env (faster-whisper, jiwer, SpeechBrain ECAPA)
scripts/build_testset.py     builds data/ (fixed seed)
scripts/score.py             scores one model's outputs -> results.json "quality"
scripts/collect_results.py   builds results/summary.csv and the tables below
scripts/score_soft.py        soft mode (no enrollment) score; --collect builds results/soft_summary.csv + table
models/plan.json             execution order and folder names
models/<slug>/              one folder per xlsx row, no number prefix (own .venv, gitignored)
                             + 2 extra soft-mode separators (mossformer2-ss-16k, sepformer-whamr16k)
results/summary.csv          one row per model
data/, cache/                test set and model caches (gitignored)
```

How one model is measured:

```
 data/manifest.json ──► models/<slug>/benchmark.py ──► outputs/ (wav | json | npz | txt)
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
cd models/silero-vad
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
| embed | 160 clean crops (40 speakers × 4, 3–8 s) and 12,720 trials (240 target) | for EER (easy) |
| embed_hard | the 24 clean enrollment clips against crops of the noisy synthetic mixtures: 24 "target talks over interferer" crops (4 s) and 9 "interferer only" crops. 792 trials (49 target). Built from the synthetic files with no randomness, and not listed in `manifest.json` | for EER (gate-like) |

- Activity truth (synthetic) comes from an energy detector on each clean source. No model is used, so no VAD gets an advantage.
- Activity truth (real) comes from Krisp's segment labels: target = primary + mix.
- Timing subset: 6 synthetic mixtures + 2 Krisp files (`"timing": true` in the manifest).
- AMI is not included yet (optional).

## Measurement protocol

- Quality pass: every item runs once. The first call is the warm-up.
- Timing: the timing subset runs 3 times and the median pass time is reported. RTF = processing time / audio time (lower is better). RTFx = 1 / RTF.
- Streaming models get audio in their own chunk size. Recorded: algorithmic latency (chunk + lookahead), per-chunk compute (mean / p50 / p95 / max), and first-output latency. Real-time OK means p95 chunk compute < chunk duration.
- Offline models also get an algorithmic latency: how much audio they must see before they can output anything. That is the processing window (e.g. TIGER 10 s), the model's lookahead (e.g. FireRedVAD offline 1.6 s), the segment length (speaker embeddings), or "whole file" (clustering diarizers). "(card)" means it was taken from the paper or model card, not measured.
- Also recorded: load time, params (counted from the loaded model, or "(card)"), disk size, peak GPU memory (NVML, above the idle baseline), peak RAM (RSS), precision, and CPU threads.
- The benchmark GPU is otherwise empty during timed runs.
- **Known issue: the T4 is shared.** Other people's GPU jobs (not the stopped containers) ran on the T4 during at least three of our runs (seen 2026-11-30: WeSep, SAM-Audio twice). They caused two out-of-memory errors, and the affected runs were redone or documented. Earlier runs did not watch the GPU's process list, so some speed numbers may include such overlap (not verified). The WeSep rerun and later GPU smoke tests logged the process list every 5 s.
- **Known issue: the T4 throttles itself.** It idles at about 82 °C (max operating 85 °C; passive card, weak airflow). Under sustained load the driver's thermal slowdown drops the SM clock from 1,590 MHz to as low as 300 MHz within about 30 s (seen 2026-11-29). So all T4 speed numbers here are throttled numbers. Long runs suffer more than short ones, so compare GPU speeds with care. Quality numbers are not affected. From row 37 (Sortformer v2.1) on, `results.json` also records the SM clock (min / median / max), the max temperature and the share of samples under thermal throttling (`memory.gpu_sm_clock_mhz`, `gpu_temp_max_c`, `gpu_thermal_throttle_frac`).

Quality by approach:

| Approach | Metrics |
|---|---|
| Extract / enhance | SI-SDR, SI-SDRi (synthetic); Whisper WER raw → processed (corpus WER, plus median per-item WER because one Whisper repetition loop can swamp the corpus number); background words leaked per minute in Krisp secondary-only segments |
| Separate + pick | pick the stream with the highest cosine to the enrollment (SpeechBrain `spkrec-ecapa-voxceleb` for all models), then score as Extract; also pick agreement with the SI-SDR oracle |
| Gate (diarization, VAD + verification) | target frame precision / recall / F1 (10 ms); WER on gated audio (mixture × mask); leaked words. Sortformer-style models: enrollment fed first, channel 0 = target, drift rate reported |
| TS-ASR | WER of the target transcript |
| Speaker embedding | EER and minDCF (p_target 0.01) on the clean and the hard trial lists; extraction time per second of audio. The clean list is too easy for strong models (0% EER). The hard list has only 49 target trials, so 1 trial ≈ 2% EER |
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
| 01 | Silero VAD v6 | VAD | 243.6K | Yes | MIT (yes) | Silero | [link](https://github.com/snakers4/silero-vad) | [models/silero-vad/](models/silero-vad/) | done |
| 02 | TEN-VAD | VAD | 75.5K | Yes | Apache-2.0 + non-compete clause (unclear) | Agora (TEN framework) | [link](https://github.com/TEN-framework/ten-vad) | [models/ten-vad/](models/ten-vad/) | done |
| 03 | FireRedVAD | VAD | 567.9K | Yes | Check repo (unclear) | FireRedTeam (Xiaohongshu) | [link](https://github.com/FireRedTeam/FireRedVAD) | [models/fireredvad/](models/fireredvad/) | done |
| 04 | TIGER | Separate + pick | 821.9K | Not stated | Apache-2.0 (yes) | Tsinghua (Kai Li et al.) | [link](https://huggingface.co/JusperLee/TIGER-speech) | [models/tiger/](models/tiger/) | done |
| 05 | ReDimNet2 (B0–B6) | Speaker embedding | 12.39M | — | MIT (yes) | PalabraAI | [link](https://huggingface.co/PalabraAI/redimnet2) | [models/redimnet2/](models/redimnet2/) | done |
| 06 | tse-conv-tasnet-48k | Extract | 1.45M (card) | Yes | Check card (unclear) | penta2himajin (mellonella project) | [link](https://huggingface.co/penta2himajin/tse-conv-tasnet-48k) | [models/tse-conv-tasnet-48k/](models/tse-conv-tasnet-48k/) | blocked (weights not public (HF repo gone)) |
| 07 | pyannote segmentation-3.0 | Gate (component) | 1.47M | Via diart (rolling windows) | MIT (gated) (yes) | pyannote | [link](https://huggingface.co/pyannote/segmentation-3.0) | [models/pyannote-segmentation-3/](models/pyannote-segmentation-3/) | done |
| 08 | DeepFilterNet3 | Noise suppression (baseline) | 2.14M | Yes | MIT / Apache-2.0 (yes) | Hendrik Schröter | [link](https://github.com/Rikorose/DeepFilterNet) | [models/deepfilternet3/](models/deepfilternet3/) | done |
| 09 | Hush | Extract (no enrollment) | 2.28M | Yes | Apache-2.0 (yes) | Weya AI | [link](https://huggingface.co/weya-ai/hush) | [models/hush/](models/hush/) | done |
| 10 | 3D-Speaker CAM++ / ERes2Net-base / ERes2NetV2 | Speaker embedding | 7.18M | — | Apache-2.0 (yes) | Alibaba | [link](https://github.com/modelscope/3D-Speaker) | [models/3dspeaker-campp-eres2net/](models/3dspeaker-campp-eres2net/) | done |
| 11 | WeSpeaker ResNet34-LM (pyannote) | Speaker embedding | 6.63M | — | CC-BY-4.0 (gated) (yes) | pyannote / WeNet | [link](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM) | [models/wespeaker-resnet34-lm/](models/wespeaker-resnet34-lm/) | done |
| 12 | VAD + speaker-verification gate (DIY) | Gate | 7.42M | Yes | Depends on parts (yes) | — | [link](https://github.com/snakers4/silero-vad) | [models/vad-verification-gate/](models/vad-verification-gate/) | done |
| 13 | diarize (PyPI) | Gate (offline 2nd pass) | 6.87M | No (CPU-only) | Apache-2.0 (yes) | Community | [link](https://pypi.org/project/diarize/) | [models/diarize-pypi/](models/diarize-pypi/) | done |
| 14 | diart + speaker verification | Gate | 8.11M | Yes | MIT (code) + each model's license (yes) | Juan Coria; P. Burke (2026 paper) | [link](https://github.com/juanmc2005/diart) | [models/diart-verification/](models/diart-verification/) | done |
| 15 | pyannote speaker-diarization-3.1 | Gate (offline 2nd pass) | 8.11M | No | MIT (gated) (yes) | pyannote | [link](https://huggingface.co/pyannote/speaker-diarization-3.1) | [models/pyannote-diarization-3.1/](models/pyannote-diarization-3.1/) | done |
| 16 | pyannote speaker-diarization-community-1 | Gate (offline 2nd pass) | 8.11M | No | CC-BY-4.0 (gated) (yes) | pyannote / pyannoteAI | [link](https://huggingface.co/pyannote/speaker-diarization-community-1) | [models/pyannote-community-1/](models/pyannote-community-1/) | done |
| 17 | sherpa-onnx speaker diarization | Gate (offline 2nd pass) | 8.73M | No (offline API) | Apache-2.0 (yes) | k2-fsa (Next-gen Kaldi) | [link](https://github.com/k2-fsa/sherpa-onnx) | [models/sherpa-onnx-diarization/](models/sherpa-onnx-diarization/) | done |
| 18 | 3D-Speaker diarization pipeline | Gate (offline 2nd pass) | 6.85M | No | Apache-2.0 (yes) | Alibaba | [link](https://github.com/modelscope/3D-Speaker) | [models/3dspeaker-diarization/](models/3dspeaker-diarization/) | done |
| 19 | WhisperX | Gate (offline 2nd pass) | 8.11M | No | BSD-2-Clause (yes) | Max Bain | [link](https://github.com/m-bain/whisperX) | [models/whisperx/](models/whisperx/) | done |
| 20 | Senko | Gate (offline 2nd pass) | 8.40M | No (very fast) | MIT (yes) | narcotic-sh | [link](https://github.com/narcotic-sh/senko) | [models/senko/](models/senko/) | done |
| 21 | LS-EEND | Gate | 11.18M | Yes (frame-wise) | Check repo (unclear) | Westlake Univ. (Di Liang, Xiaofei Li) | [link](https://github.com/Audio-WestlakeU/FS-EEND) | [models/ls-eend/](models/ls-eend/) | done |
| 22 | TD-SpeakerBeam (ESPnet pretrained) | Extract | 41.47M | No (non-causal config) | CC-BY-4.0 (yes) | Wangyou Zhang (ESPnet) | [link](https://huggingface.co/wyz/td_speakerbeam_with_rawnet3_on_wsj0_2mix) | [models/td-speakerbeam-espnet/](models/td-speakerbeam-espnet/) | done |
| 23 | ReDimNet2+ | Speaker embedding | 12.39M | — | Apache-2.0 (yes) | lab260 | [link](https://huggingface.co/lab260/redimnet2-plus) | [models/redimnet2-plus/](models/redimnet2-plus/) | done |
| 24 | voiceprint-focus x16 | Extract | 17.00M (est.) | Yes | Code Apache-2.0; weights Research Use Only (no) | Ximo0519 (community) | [link](https://github.com/Ximo0519/voiceprint-focus) | [models/voiceprint-focus/](models/voiceprint-focus/) | blocked (license forbids for-profit evaluation (owner decision)) |
| 25 | SpeechBrain ECAPA-TDNN | Speaker embedding | 20.77M | — | Apache-2.0 (yes) | SpeechBrain | [link](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | [models/speechbrain-ecapa/](models/speechbrain-ecapa/) | done |
| 26 | USEF-TSE / USEF-Laura-TSE | Extract | 15.64M | No | Check repo (unclear) | Bang Zeng & Ming Li (DKU) | [link](https://github.com/ZBang/USEF-TSE) | [models/usef-tse/](models/usef-tse/) | done |
| 27 | TitaNet-Large | Speaker embedding | 25.33M | — | CC-BY-4.0 (yes) | NVIDIA | [link](https://huggingface.co/nvidia/speakerverification_en_titanet_large) | [models/titanet-large/](models/titanet-large/) | done |
| 28 | SUPlime | Gate (offline 2nd pass) | 139.54M | No | CC BY-NC 4.0 weights; MIT code (no) | Re:WayAI | [link](https://huggingface.co/rewayai/suplime) | [models/suplime/](models/suplime/) | done |
| 29 | WeSpeaker SimAM-ResNet34 / ResNet100 (VoxBlink2) | Speaker embedding | 25.21M | — | Check VoxBlink2 data terms (unclear) | WeNet | [link](https://github.com/wenet-e2e/wespeaker) | [models/wespeaker-simam-resnet/](models/wespeaker-simam-resnet/) | done |
| 30 | DiariZen | Gate (offline 2nd pass) | 76.09M | No | MIT code; CC BY-NC 4.0 weights (no) | BUT Speech@FIT | [link](https://github.com/BUTSpeechFIT/DiariZen) | [models/diarizen/](models/diarizen/) | done |
| 31 | VoxLock | Extract | 24.51M | Yes | Apache-2.0 (yes) | Arbaz Siddiqui (community) | [link](https://github.com/arbazsiddiqui/voxlock) | [models/voxlock/](models/voxlock/) | done |
| 32 | ECAPA2 | Speaker embedding | 27.11M | — | CC-BY-NC-4.0 (no) | Jenthe Thienpondt (Ghent Univ.) | [link](https://huggingface.co/Jenthe/ECAPA2) | [models/ecapa2/](models/ecapa2/) | done |
| 33 | NeMo cascaded diarizer (TitaNet + MSDD) | Gate (offline 2nd pass) | 28.84M | No | Apache-2.0 code; TitaNet CC-BY-4.0 (yes) | NVIDIA | [link](https://docs.nvidia.com/nemo/speech/latest/asr/speaker_diarization/models.html) | [models/nemo-cascaded-diarizer/](models/nemo-cascaded-diarizer/) | done |
| 34 | ClearerVoice-Studio TSE | Extract | 11.14M | No | Apache-2.0 (verify per model) (unclear) | Alibaba (Tongyi) | [link](https://github.com/modelscope/ClearerVoice-Studio) | [models/clearervoice-tse/](models/clearervoice-tse/) | done |
| 35 | pyannote speech-separation-ami-1.0 (PixIT / ToTaToNet) | Separate + pick | 341.42M | No (5 s chunks) | MIT (gated) (yes) | Joonas Kalda / pyannote | [link](https://huggingface.co/pyannote/speech-separation-ami-1.0) | [models/pyannote-separation-ami/](models/pyannote-separation-ami/) | done |
| 36 | Nemotron 3 Diarization + enrollment prefeed | Gate | 99.23M | Yes | OpenMDW-1.1 (commercial OK) (yes) | NVIDIA | [link](https://huggingface.co/nvidia/Nemotron-3-Diarization) | [models/nemotron3-diarization/](models/nemotron3-diarization/) | done |
| 37 | Streaming Sortformer 4spk v2.1 + enrollment prefeed | Gate | 117.69M | Yes | NVIDIA Open Model License (yes) | NVIDIA | [link](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) | [models/sortformer-4spk-v2.1/](models/sortformer-4spk-v2.1/) | done |
| 38 | Audar-Diarization-V1 | Gate | 117.70M | Yes | AudarAI Community License v1.0 (limited commercial; enterprise license for large-scale / MaaS) (unclear) | Audar AI (community fine-tune) | [link](https://huggingface.co/audarai/Audar-Diarization-V1) | [models/audar-diarization-v1/](models/audar-diarization-v1/) | done |
| 39 | Ultra-Sortformer 8spk | Gate | 117.70M | Yes | Apache-2.0 on fine-tune; NVIDIA OML on base (unclear) | devsy0117 / mago-ai (community) | [link](https://huggingface.co/mago-ai/ultra_diar_streaming_sortformer_8spk_v1) | [models/ultra-sortformer-8spk/](models/ultra-sortformer-8spk/) | done |
| 40 | G-STAR Streaming Sortformer 8spk v0 | Gate | 117.70M | Yes | Not stated (base: NVIDIA OML) (unclear) | G-STAR-SA-ASR (community) | [link](https://huggingface.co/G-STAR-SA-ASR/gstar_streaming_sortformer_8spk_v0) | [models/gstar-sortformer-8spk/](models/gstar-sortformer-8spk/) | done |
| 41 | WhisperLiveKit | Gate (framework) | Diarizer: Sortformer ~117M or diart (Whisper not counted) (sheet) | Yes | MIT (WLK code); SimulStreaming backend dual-licensed (yes) | Quentin Fuxa | [link](https://github.com/QuentinFuxa/WhisperLiveKit) | [models/whisperlivekit/](models/whisperlivekit/) | done |
| 42 | multitalker-parakeet-streaming-0.6b-v1 | TS-ASR | 739.98M | Yes | Check card (unclear) | NVIDIA | [link](https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1) | [models/multitalker-parakeet-0.6b/](models/multitalker-parakeet-0.6b/) | done |
| 43 | DiCoW v3.3 | TS-ASR | 891.99M | No (30 s windows) | CC-BY-4.0 weights; Apache-2.0 code (yes) | BUT Speech@FIT | [link](https://huggingface.co/BUT-FIT/DiCoW_v3_3) | [models/dicow-v3.3/](models/dicow-v3.3/) | done |
| 44 | SE-DiCoW | TS-ASR | 1.10B | No | CC-BY-4.0 (verify) (unclear) | BUT Speech@FIT | [link](https://huggingface.co/BUT-FIT/SE-DiCoW) | [models/se-dicow/](models/se-dicow/) | done |
| 45 | SoloSpeech | Extract | 596.33M | No | Check repo (unclear) | Helin Wang et al. | [link](https://github.com/WangHelin1997/SoloSpeech) | [models/solospeech/](models/solospeech/) | skipped (too slow for this GPU: RTF ~29 on the T4 (full test set would need ~5-6 h); skipped by owner decision) |
| 46 | AuK | Extract (generative foundation model) | Not stated (sheet) | No | Check repo (unclear) | Tencent Hunyuan | [link](https://github.com/Tencent-Hunyuan/AuK) | [models/auk/](models/auk/) | blocked (needs ~17 GiB VRAM even with CPU offload (T4 has 15 GB); its TSE is text-prompted (by what the speaker says), not enrollment-based) |
| 47 | SAM-Audio | Separate (text/visual/span prompts) | 3.57B | No | SAM License (commercial OK, use restrictions) (yes) | Meta FAIR | [link](https://huggingface.co/facebook/sam-audio-large-tv) | [models/sam-audio/](models/sam-audio/) | skipped (full run not done: the shared T4 was in use by another session (OOM); one-file tests show it extracts the wrong speaker) |
| 48 | REAL-TSE causal baselines (spk_emb_causal_100, tfmap_context_causal_100) | Extract | 27.24M | Yes (≤100 ms rule) | WeSep code Apache-2.0; checkpoint license unclear (unclear) | REAL-TSE / WeSep authors | [link](https://github.com/REAL-TSE/wesep-real-tse) | [models/real-tse-causal/](models/real-tse-causal/) | done |
| 49 | WeSep toolkit | Extract (toolkit) | 27.62M | Causal recipes | Apache-2.0 (yes) | WeNet community | [link](https://github.com/wenet-e2e/WeSep) | [models/wesep-toolkit/](models/wesep-toolkit/) | done |
| 50 | SpeakerBeam (BUT, Asteroid) | Extract (train yourself) | — (sheet) | Causal possible | Check repo (unclear) | BUT / NTT authors | [link](https://github.com/butspeechfit/speakerbeam) | [models/speakerbeam-but/](models/speakerbeam-but/) | docs-only |
| 51 | TS-SUPERB | Toolkit | — (sheet) | — | Check repo (unclear) | BUT Speech@FIT | [link](https://github.com/BUTSpeechFIT/TS_SUPERB) | [models/ts-superb/](models/ts-superb/) | docs-only |
| 52 | Legacy TSE research code (SpEx+, WASE, LiMuSE, speaker_extraction, UniversalSpeakerExtraction) | Extract (research) | — (sheet) | No | Check each repo (unclear) | Various | [link](https://github.com/gemengtju/SpEx_Plus) | [models/legacy-tse-code/](models/legacy-tse-code/) | docs-only |
| 53 | Personal VAD / HyWA PVAD | Gate (frame-level) | ~130K (PVAD paper) (sheet) | Yes (paper) | Paper only; Google holds a patent on PVAD 2.0 (no) | Google; HyWA authors | [link](https://arxiv.org/abs/1908.04284) | [models/personal-vad/](models/personal-vad/) | docs-only |
| 54 | Asymmetric CFG TS-ASR (enrollment-conditioned Whisper) | TS-ASR (paper) | — (sheet) | — | Paper (unclear) | — | [link](https://arxiv.org/abs/2609.30476) | [models/asymmetric-cfg-ts-asr/](models/asymmetric-cfg-ts-asr/) | docs-only |
| 55 | FluidAudio | Gate | Sortformer 117M / LS-EEND ~10M (sheet) | Yes | Apache-2.0 (SDK) (yes) | FluidInference | [link](https://github.com/FluidInference/FluidAudio) | [models/fluidaudio/](models/fluidaudio/) | docs-only |
| 56 | Falcon | Extract (audio + video) | Not stated (sheet) | Yes (causal) | Check repo (unclear) | Kai Li et al. (NeurIPS 2026) | [link](https://github.com/JusperLee/Falcon) | [models/falcon/](models/falcon/) | docs-only |
| 57 | DAVE | Extract (audio + video) | TIGER-M backbone 2.56M (sheet) | No | Check repo (unclear) | TaurenMountain | [link](https://huggingface.co/TaurenMountain/DAVE) | [models/dave/](models/dave/) | docs-only |
| 58 | Tap2Listen | Extract (audio + video) | Not stated (sheet) | Yes (paper) | Paper (unclear) | Hansol Park et al. | [link](https://arxiv.org/abs/2610.36643) | [models/tap2listen/](models/tap2listen/) | docs-only |
<!-- OVERVIEW:END -->

## Benchmark results

<!-- RESULTS:BEGIN -->
GPU: Tesla T4. Test set: tsebench-v1 (manifest 0e02e295d6076576).

| # | Model | Device | Precision | RTF | Algorithmic latency | p95 chunk compute | Peak GPU mem | Peak RAM | Key quality metric |
|---|---|---|---|---|---|---|---|---|---|
| 01 | Silero VAD v6 | cuda | fp32 | 0.0313 | 32 ms | 1.425 ms (RT OK) | 152 MB | 838 MB | speech F1 syn 0.988 / real 0.869 |
| 02 | TEN-VAD | cpu | fp32 (native lib) | 0.0152 | 16 ms | 0.383 ms (RT OK) | n/a (cpu) | 61 MB | speech F1 syn 0.987 / real 0.899 |
| 03 | FireRedVAD (Stream-VAD) | cuda | fp32 | 0.5315 | 25 ms | 7.355 ms (RT OK) | 152 MB | 644 MB | speech F1 syn 0.988 / real 0.873 |
| 04 | TIGER (speech) | cuda | fp32 | 0.169 | 10 s (separation window) | n/a | 1364 MB | 1180 MB | WER syn 31.3%→17.8%, real 26.5%→15.0%; SI-SDRi 8.2 dB; leak 42.0→15.0 w/min |
| 05 | ReDimNet2-B6 | cuda | fp32 | 0.0114 | segment length, 3-8 s here | n/a | 1762 MB | 1102 MB | EER clean 0.0%, hard 8.2% (minDCF 0.245) |
| 07 | pyannote segmentation-3.0 (as VAD) | cuda | fp32 | 0.0026 | 10 s (10 s segmentation window (offline, 1 s step)) | n/a | 1292 MB | 1169 MB | speech F1 syn 0.986 / real 0.885 |
| 08 | DeepFilterNet3 | cuda | fp32 | 0.0083 | 40 ms (card) | n/a | 1628 MB | 2747 MB | WER syn 31.3%→61.6%, real 26.5%→25.8%; SI-SDRi -1.5 dB; leak 42.0→22.4 w/min |
| 09 | Hush | cpu | fp32 (ONNX, native lib) | 0.0774 | 20 ms | 1.477 ms (RT OK) | n/a (cpu) | 87 MB | WER syn 31.3%→39.9%, real 26.5%→14.8%; SI-SDRi -0.3 dB; leak 42.0→1.5 w/min |
| 10 | 3D-Speaker CAM++ (VoxCeleb) | cuda | fp32 | 0.013 | segment length, 3-8 s here | n/a | 190 MB | 1139 MB | EER clean 0.0%, hard 6.1% (minDCF 0.399) |
| 11 | WeSpeaker ResNet34-LM (pyannote) | cuda | fp32 | 0.0024 | segment length, 3-8 s here | n/a | 232 MB | 1443 MB | EER clean 0.4%, hard 6.2% (minDCF 0.204) |
| 12 | VAD + verification gate (Silero + CAM++) | cuda | fp32 | 0.0844 | 1.032 s | 108.483 ms (RT OK) | 200 MB | 1267 MB | target F1 syn 0.317 / real 0.693; WER syn 31.3%→80.7%, real 26.5%→45.6% |
| 13 | diarize (PyPI) + enrollment pick | cpu | fp32 | 0.2476 | whole file (offline clustering) | n/a | n/a (cpu) | 785 MB | target F1 syn 0.305 / real 0.684; WER syn 31.3%→83.0%, real 26.5%→48.1% |
| 14 | diart + enrollment prefeed (seg-3.0 + WeSpeaker R34-LM) | cuda | fp32 | 0.2813 | 500 ms | 172.262 ms (RT OK) | 264 MB | 1318 MB | target F1 syn 0.796 / real 0.929; WER syn 31.3%→42.2%, real 26.5%→11.4%; ch0 drift 2.9% |
| 15 | pyannote speaker-diarization-3.1 + enrollment pick (best speaker) | cuda | fp32 | 0.1014 | whole file (offline clustering) | n/a | 2830 MB | 1574 MB | target F1 syn 0.88 / real 0.95; WER syn 31.3%→35.7%, real 26.5%→6.5% |
| 16 | pyannote speaker-diarization-community-1 + enrollment pick (best speaker) | cuda | fp32 | 0.1031 | whole file (offline clustering) | n/a | 2830 MB | 1766 MB | target F1 syn 0.847 / real 0.946; WER syn 31.3%→37.5%, real 26.5%→7.1% |
| 17 | sherpa-onnx diarization + enrollment pick (best speaker) | cpu | fp32 (ONNX Runtime) | 0.1695 | whole file (offline clustering) | n/a | n/a (cpu) | 387 MB | target F1 syn 0.883 / real 0.943; WER syn 31.3%→24.6%, real 26.5%→9.7% |
| 18 | 3D-Speaker diarization + enrollment pick (best speaker) | cuda | fp32 | 0.0195 | whole file (offline clustering) | n/a | 618 MB | 1787 MB | target F1 syn 0.809 / real 0.983; WER syn 31.3%→31.3%, real 26.5%→6.1% |
| 19 | WhisperX (large-v3-turbo + community-1) target transcript | cuda | fp16 (ASR), fp32 (alignment, diarization) | 0.2684 | whole file (offline ASR + clustering) | n/a | 5634 MB | 2564 MB | WER syn 31.3%→62.2%, real 26.5%→8.5%; leak 42.0→1.3 w/min |
| 20 | Senko + enrollment pick (best speaker) | cuda | fp32 | 0.0109 | whole file (offline clustering) | n/a | 988 MB | 2573 MB | target F1 syn 0.804 / real 0.944; WER syn 31.3%→54.1%, real 26.5%→6.2% |
| 21 | LS-EEND (DIHARD III) + enrollment prefeed | cuda | fp32 | 0.2089 | 1.07 s | 23.463 ms (RT OK) | 206 MB | 1062 MB | target F1 syn 0.928 / real 0.943; WER syn 31.3%→18.2%, real 26.5%→8.3%; ch0 drift 0.0% |
| 22 | TD-SpeakerBeam (ESPnet, wsj0-2mix) + RawNet3 | cuda | fp32 | 0.0229 | whole file (non-causal TCN) | n/a | 3226 MB | 1422 MB | WER syn 31.3%→69.5%, real 26.5%→101.4%; SI-SDRi -11.7 dB; leak 42.0→78.4 w/min |
| 23 | ReDimNet2+ (B6, robust) | cuda | fp32 | 0.0129 | segment length, 3-8 s here | n/a | 1762 MB | 1197 MB | EER clean 0.0%, hard 6.1% (minDCF 0.143) |
| 25 | SpeechBrain ECAPA-TDNN | cuda | fp32 | 0.0037 | segment length, 3-8 s here | n/a | 436 MB | 1188 MB | EER clean 0.4%, hard 12.1% (minDCF 0.378) |
| 26 | USEF-TFGridNet (wham!) | cuda | fp32 | 0.8044 | 8 s (8 s processing window (offline model)) | n/a | 2896 MB | 1076 MB | WER syn 31.3%→11.3%, real 26.5%→29.2%; SI-SDRi 1.0 dB; leak 42.0→2.1 w/min |
| 27 | TitaNet-Large (NeMo) | cuda | fp32 | 0.003 | segment length, 3-8 s here | n/a | 506 MB | 2061 MB | EER clean 0.5%, hard 2.3% (minDCF 0.143) |
| 28 | SUPlime + enrollment pick (best speaker) | cuda | fp32 | 0.7694 | whole file (offline clustering) | n/a | 11300 MB | 2929 MB | target F1 syn 0.845 / real 0.96; WER syn 31.3%→29.6%, real 26.5%→7.3% |
| 29 | WeSpeaker SimAM-ResNet34 (VoxBlink2+VoxCeleb2) | cuda | fp32 (ONNX Runtime) | 0.0195 | segment length, 3-8 s here | n/a | 636 MB | 1024 MB | EER clean 0.0%, hard 6.1% (minDCF 0.286) |
| 30 | DiariZen large + enrollment pick (best speaker) | cuda | fp32 | 0.2162 | whole file (offline clustering) | n/a | 13472 MB | 2230 MB | target F1 syn 0.903 / real 0.95; WER syn 31.3%→19.1%, real 26.5%→5.7% |
| 31 | VoxLock (int8) | cpu | int8 (ONNX Runtime) | 1.4175 | 64 ms | 61.868 ms (RT NO) | n/a (cpu) | 234 MB | WER syn 31.3%→14.4%, real 26.5%→9.6%; SI-SDRi 7.9 dB; leak 42.0→7.2 w/min |
| 32 | ECAPA2 | cuda | fp32 | 0.2967 | segment length, 3-8 s here | n/a | 2098 MB | 1150 MB | EER clean 0.0%, hard 10.2% (minDCF 0.358) |
| 33 | NeMo cascaded diarizer (TitaNet + MSDD) + enrollment pick (best speaker) | cuda | fp32 | 0.0504 | whole file (offline clustering) | n/a | 1912 MB | 2541 MB | target F1 syn 0.852 / real 0.963; WER syn 31.3%→27.4%, real 26.5%→6.1% |
| 34 | ClearerVoice-Studio SpEx+ (WSJ0-2mix, 8 kHz) | cuda | fp32 | 0.0165 | whole file (non-causal model, gLN over the file) | n/a | 2486 MB | 894 MB | WER syn 31.3%→39.8%, real 26.5%→88.1%; SI-SDRi -4.0 dB; leak 42.0→54.9 w/min |
| 35 | pyannote speech-separation-ami-1.0 (separate + ECAPA pick) | cuda | fp32 | 0.5036 | whole file (5 s sliding windows + global clustering) | n/a | 3660 MB | 5750 MB | WER syn 31.3%→137.5%, real 26.5%→26.0%; SI-SDRi -11.2 dB; leak 42.0→10.1 w/min |
| 36 | Nemotron 3 Diarization + enrollment prefeed (low) | cuda | fp32 | 0.2354 | 1.04 s | 264.757 ms (RT OK) | 816 MB | 2143 MB | target F1 syn 0.971 / real 0.949; WER syn 31.3%→10.7%, real 26.5%→5.6%; ch0 drift 0.0% |
| 37 | Streaming Sortformer 4spk v2.1 + enrollment prefeed (low) | cuda | fp32 | 0.401 | 1.04 s | 255.039 ms (RT OK) | 1346 MB | 2172 MB | target F1 syn 0.961 / real 0.94; WER syn 31.3%→7.3%, real 26.5%→10.1%; ch0 drift 2.9% |
| 38 | Audar-Diarization-V1 + enrollment prefeed (low) | cuda | fp32 | 0.4037 | 1.04 s | 255.4 ms (RT OK) | 904 MB | 2218 MB | target F1 syn 0.941 / real 0.913; WER syn 31.3%→17.6%, real 26.5%→15.3%; ch0 drift 0.0% |
| 39 | Ultra-Sortformer 8spk v1 + enrollment prefeed (low) | cuda | fp32 | 0.4021 | 1.04 s | 254.692 ms (RT OK) | 1346 MB | 2092 MB | target F1 syn 0.942 / real 0.873; WER syn 31.3%→10.9%, real 26.5%→24.2%; ch0 drift 0.0% |
| 40 | G-STAR Streaming Sortformer 8spk v0 + enrollment prefeed (low) | cuda | fp32 | 0.4042 | 1.04 s | 255.869 ms (RT OK) | 1346 MB | 2182 MB | target F1 syn 0.915 / real 0.961; WER syn 31.3%→19.6%, real 26.5%→8.2%; ch0 drift 2.9% |
| 41 | WhisperLiveKit (faster-whisper large-v3-turbo + Sortformer v2) + enrollment prefeed | cuda | auto (CTranslate2 compute_type=auto) / fp32 (Sortformer) | not measured | LocalAgreement: a word is committed once two Whisper passes agree; see commit latency | n/a | 2178 MB | 2922 MB | WER syn 31.3%→48.0%, real 26.5%→25.8%; leak 42.0→7.7 w/min |
| 42 | multitalker-parakeet-streaming-0.6b-v1 + Sortformer v2.1 + enrollment prefeed | cuda | amp (autocast, card default) | 0.4638 | 1.12 s | 517.527 ms (RT OK) | 5918 MB | 4063 MB | WER syn 31.3%→12.2%, real 26.5%→18.5%; leak 42.0→1.0 w/min |
| 43 | DiCoW v3.3 on DiariZen-Large (enrollment pick) | cuda | fp32 | 0.5401 | whole file (offline: needs the full diarization; decodes 30 s windows) | n/a | 4446 MB | 4430 MB | WER syn 31.3%→34.0%, real 26.5%→9.7%; leak 42.0→4.4 w/min |
| 44 | SE-DiCoW on DiariZen-Large (enrollment pick) | cuda | fp32 | 0.652 | whole file (offline: needs the full diarization; decodes 30 s windows) | n/a | 5626 MB | 4981 MB | WER syn 31.3%→29.4%, real 26.5%→11.8%; leak 42.0→5.4 w/min |
| 48 | REAL-TSE baseline tfmap_context_causal_100 (WeSep BSRNN) | cuda | fp32 | 0.0423 | 32 ms (one 512-sample STFT window (causal BSRNN); not run as a stream here) | n/a | 9566 MB | 1666 MB | WER syn 31.3%→13.8%, real 26.5%→7.7%; SI-SDRi 8.8 dB; leak 42.0→3.9 w/min |
| 49 | WeSep pretrained BSRNN + ECAPA (VoxCeleb1) | cuda | fp32 | 0.0538 | whole file (non-causal BSRNN) | n/a | 14236 MB | 1383 MB | WER syn 31.3%→10.8%, real 26.5%→13.1%; SI-SDRi 10.7 dB; leak 42.0→15.0 w/min |
<!-- RESULTS:END -->

## Soft mode (no enrollment)

Hard mode keeps one known user (the tables above). Soft mode gets no reference: the model must find the speakers and give one stream per speaker.

```
mixture ─► separator (2 fixed streams)          ─┐
mixture ─► diarizer ─► solo speech = voiceprint  ├─► one wav per speaker ─► which one is "the customer"?
               └─► REAL-TSE per speaker (combo) ─┘      oracle pick: best WER (upper bound)
                                                         blind pick: the stream with the most speech
```

- **Streams**: how many speakers the model gave back. True count: synthetic 2 or 3, Krisp 2.
- **All-speaker SI-SDRi**: for every true speaker, the best stream's SI-SDR gain, averaged (synthetic). Is everyone separated?
- **WER oracle / blind**: WER of the main speaker on the best stream / on the stream with the most speech.
- Separators: `python scripts/score_soft.py --model-dir models/<slug>`. Combos (demo): `demo/bench_combo.py`, then `score_soft.py --model-dir demo/bench/<slug>`. Table: `python scripts/score_soft.py --collect`.
- MossFormer2 and SepFormer are extra candidates for soft mode (not rows of the xlsx). Their folders follow the same layout.

<!-- SOFT:start -->
| Model | Streams syn / Krisp (true 2–3 / 2) | Count exact syn / Krisp | All-speaker SI-SDRi | WER syn oracle / blind | WER Krisp oracle / blind | Blind = oracle |
|---|---|---|---|---|---|---|
| TIGER (speech) | 2.0 / 2.0 | 50.0% / 100.0% | 9.5 dB | 17.8% / 93.6% | 15.0% / 15.0% | 50.0% |
| pyannote speech-separation-ami-1.0 (separate + ECAPA pick) | 2.33 / 1.5 | 29.2% / 50.0% | -5.2 dB | 89.0% / 143.2% | 26.0% / 26.0% | 67.7% |
| MossFormer2_SS_16K | 2.0 / 2.0 | 50.0% / 100.0% | 11.6 dB | 17.4% / 90.8% | 20.8% / 137.7% | 23.5% |
| SepFormer (WHAMR! 16 kHz) | 2.0 / 2.0 | 50.0% / 100.0% | 4.9 dB | 17.8% / 96.1% | 25.6% / 105.1% | 32.4% |
| Diarize + extract: Nemotron 3 + REAL-TSE | 2.62 / 2.0 | 87.5% / 60.0% | 0.2 dB | 10.2% / 60.2% | 8.2% / 8.2% | 35.3% |
| Diarize + extract: Sortformer v2.1 + REAL-TSE | 3.08 / 2.4 | 41.7% / 30.0% | 0.5 dB | 10.8% / 48.8% | 12.3% / 12.3% | 52.9% |

Raw mixture WER: synthetic 31.3%, Krisp 26.5%.
<!-- SOFT:end -->

What this shows (T4, 2026-12-02):
- **Best soft result on real calls: diarize + extract (Nemotron 3 + REAL-TSE).** Krisp WER 8.2% with no enrollment (raw 26.5%). Hard-mode REAL-TSE with an enrollment gets 7.7%. Each speaker's voiceprint comes from their own solo speech. RTF 0.195 (streamed in 200 ms pushes), extractor 307 ms per speaker per 2 s hop.
- **Its limit: speech where nobody talks alone.** Our synthetic mixtures overlap the whole time. 13 of 34 items got no voiceprint, so those tracks stay as the gated mixture. That is why its all-speaker SI-SDRi is only 0.2 dB, even though the oracle-pick WER is the best (10.2%).
- **Best pure separator: MossFormer2.** All-speaker SI-SDRi 11.6 dB (TIGER 9.5, SepFormer-WHAMR 4.9). It always gives 2 streams, so with 3 speakers one stream holds 2 voices.
- **The blind pick is the weak step.** "The stream with the most speech" works on Krisp for TIGER and the combos (blind = oracle WER). It fails for MossFormer2 and SepFormer on Krisp (137.7% / 105.1% WER): each stream is scaled to the mixture level, so residue counts as speech. It also fails on synthetic, where the interferers talk longer than the target. In a voice agent, pick the customer by channel, by who spoke first, or by the agent's own turn-taking, not by talk time alone.
- pyannote separation-ami is a meeting model (AMI). It is poor on this test set (−5.2 dB).

## Blockers

These need something only the repo owner can provide (token, license acceptance, hardware).

<!-- BLOCKERS:BEGIN -->
- 06 tse-conv-tasnet-48k: weights not public (HF repo gone)
- 24 voiceprint-focus x16: license forbids for-profit evaluation (owner decision)
- 46 AuK: needs ~17 GiB VRAM even with CPU offload (T4 has 15 GB); its TSE is text-prompted (by what the speaker says), not enrollment-based
<!-- BLOCKERS:END -->

## How to add a model

1. Add an entry to `models/plan.json` (`nn`, `slug`, `folder`, `xlsx_name`, `status`, `commercial`), and add the row to the xlsx if it is new.
2. Create `models/<slug>/` with `README.md`, `setup.sh`, `requirements.txt`, `run.py`, `benchmark.py`.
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
