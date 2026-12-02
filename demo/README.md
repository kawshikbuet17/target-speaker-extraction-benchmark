# Live demo UI

Pick a model, give the user's enrollment, then talk into the mic or play a file as a live simulation, and watch what the model does.

```
browser ── HTTPS + WebSocket ──► demo/server.py (FastAPI, demo/.venv)
  model list, enrollment,            │ one model loaded at a time (on select)
  mic (AudioWorklet, 16 kHz),        ▼
  live timeline, players     demo/worker_host.py in models/<slug>/.venv
                             + demo/adapters/<slug>.py (model-specific code)
```

## Run
```bash
# local only, then open through an SSH tunnel: ssh -L 8076:127.0.0.1:8076 <server>  ->  http://localhost:8076
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<gpu> demo/run.sh

# HTTPS on the network (the browser mic needs HTTPS or localhost); DEMO_TOKEN is optional
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<gpu> \
DEMO_HOST=0.0.0.0 DEMO_SSL_DIR=/path/with/fullchain.pem+privkey.pem demo/run.sh
# with DEMO_TOKEN set, open https://<host>:8076/?token=<secret> once; a cookie keeps you signed in
```

| Setting | Default | What it does |
|---|---|---|
| `DEMO_HOST` | `127.0.0.1` | listen address |
| `DEMO_PORT` | `8076` | port |
| `DEMO_SSL_DIR` | – | folder with `fullchain.pem` and `privkey.pem` (read in place) |
| `DEMO_TOKEN` | – (off) | optional access token (query `?token=` once, then a cookie) |
| `DEMO_IDLE_MIN` | `15` | unload an unused model after this many minutes (0 = never) |

Each model needs its own `models/<slug>/.venv` (run its `setup.sh`) and an adapter in `demo/adapters/`.

**One model for everyone.** The server holds one model on the GPU for all tabs and users. While one tab is running (mic or file), other tabs can't load, unload, enroll or start; they get a "Busy" message. The model is free again when that run stops or the tab closes.

**GPU memory.** Before loading on the GPU, the server compares the free memory with the model's estimate (`gpu_mb` in its adapter) and refuses with a clear message when less than 75% of it is free. If a model still runs out of memory (or hits a CUDA error), it is unloaded and you are told, so a broken worker is never reused.

**Live check of every model (2026-12-02).** A script played a 20 s real call as a live simulation through all 47 demo models, in every mode they support, and counted results that arrived before Stop. All of them update live (first result after 0.1–6 s). Three need more free GPU memory than the shared T4 has while other services run: SoloSpeech (~6.5 GB), SAM-Audio (~10 GB) and Multitalker Parakeet in Hard mode (~6 GB); with other services stopped they run (see their benchmark folders).

## Use
0. **Mode**: *Soft* (default: no reference, every speaker found and separated) or *Hard* (keep one enrolled user).
1. **Model**: click a model to load it (GPU or CPU); nothing is loaded before that, and only one model is in memory. Its options (latency mode, threshold, precision, …) appear below; change them and press *Apply options* to reload.
   After loading, the demo **warms up** the model and Whisper (one short pass each, on the first 4 s of your file or enrollment, or quiet noise). Start stays disabled until it is done ("warming up… 1.4 s"); the log shows the warm-up times. So the first real chunks don't pay for CUDA init, kernel compiling or loading Whisper.
2. **Input**: upload a file for *Live simulation* (fed at 1×/2×/4× speed, as if from a mic) or *Run fast*, or use the mic.
3. **Enrollment** (Hard mode only): upload a clip of the user, or record 6 s with the mic.
4. **Settings**: simulation speed, push size, follow window, when offline models run (live re-run / after each pause / at Stop), re-run interval and window, pause length and silence level, what to hear.

The **control bar** at the top stays visible while you scroll: mode, loaded model and state, *Start mic*, *Live simulation*, *Run fast*, *Stop*, *Unload* (frees the GPU: the model and Whisper), and why a button is blocked.

**Live transcript (Soniox-style).** With *show a live transcript* on, a Whisper worker (faster-whisper, default large-v3-turbo, in `eval/.venv`) re-transcribes the open part of the input every *update every* seconds. Words older than *words final after* become final and never change. Newer words are provisional (lighter, italic). Each word gets the colour of the speaker active at its time: per speaker with a diarizer (pick *diarize all speakers* on Nemotron 3 / Sortformer for several people at one mic), *user* vs *other* with target-speaker models. Whisper loads during the warm-up (or on the first Start) and unloads when idle or with *Unload*. *transcribe: the model output* runs Whisper on the gated/extracted audio instead of the raw input.

**Live re-run (offline models, the default).** Offline models can't process audio chunk by chunk. With *offline models run: live* (default), the server re-runs the model every *re-run every* seconds (default 2) on the latest *window* seconds of audio (default 30; 0 = everything so far), in the background. A new run starts only when the last one is done, so a slow model just updates less often. Inside the window the result is replaced; before it, it is kept. Speakers, colours, output audio, segments and the model's transcript update while you talk. Stop runs the model once more on the whole recording and writes the per-speaker files.
```
every 2 s ─► model(last 30 s) ─► speakers ─► LabelMemory (votes per 0.1 s over all runs) ─► stable names/colours
                               └► output audio: only the new part is sent
```
Speaker names stay stable: each new cluster takes the name it overlaps most in the vote history (one-to-one). One odd run (a speaker split into pieces, or two merged) can't flip the colours; a new speaker gets a new name.

**Pause trigger (offline models).** With *offline models run: after each pause*, the server watches the input level in 20 ms frames. When speech is followed by a quiet stretch longer than *pause length* (default 1.5 s; quiet = below *silence* dBFS, default −45), it runs the model on the speech since the last cut, in the background, while audio keeps coming in. Each processed span is shaded on the timeline, and its result appears at the right time. *Stop* processes the last span. With *only at Stop*, the model runs once on the whole recording.

**Soft separation for many speakers (diarize + extract).** The two *Diarize + extract* entries (Soft mode) run two models as one: a streaming diarizer (Nemotron 3, up to 8 speakers, or Sortformer v2.1, up to 4) and REAL-TSE. No enrollment is given. Each speaker's voiceprint is cut from their own solo speech.
```
mic ─► diarizer (all speakers, live) ─► who speaks when (10 ms frames)
          │
          └─ frames where only spk k talks ─► spk k voiceprint (needs 3 s, grows to 6 s)
every 2 s, for each speaker who talked in those 2 s:
   voiceprint ready?  yes ─► REAL-TSE on (4 s context + 2 s) ─► keep last 2 s ─► level-match, gate ─► spk k track
                      no  ─► the mixture, gated to spk k's activity (stand-in)
Stop ─► one wav per speaker
```
*hear speaker* plays one speaker's extracted audio live. All numbers above are options. On the T4 it adds about 1.5 GB, one extraction takes about 0.43 s per speaker per 2 s hop (real time up to about 4 people talking at once), and output is about 3 s behind.
Limit: a speaker who never talks alone never gets a voiceprint (fully overlapped speech, like our synthetic mixtures), so their track stays the gated mixture.

Benchmark the combos on the test set (no enrollment), then score them in soft mode:
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<gpu> demo/.venv/bin/python demo/bench_combo.py combo-nemotron-realtse
eval/.venv/bin/python scripts/score_soft.py --model-dir demo/bench/combo-nemotron-realtse --name "Diarize + extract: Nemotron 3 + REAL-TSE"
eval/.venv/bin/python scripts/score_soft.py --collect      # README "Soft mode" table
```
Measured on the T4: Nemotron combo RTF 0.195, Sortformer combo 0.259; REAL-TSE about 305 ms per speaker per 2 s hop; Krisp WER 8.2% / 12.3% with no enrollment (raw 26.5%). Details: `demo/bench/<slug>/results/`.

**Live separation (MossFormer2, SepFormer, TIGER).** These separators are offline models. The demo runs them live on a sliding window:
```
every hop (2 s):  separate [4 s context + new 2 s] ─► 2 streams
                  scale the streams so they add up to the input (least squares)
                  match each stream to the one already shown (cosine on the context) ─► speaker keeps its colour
                  emit the new 2 s of each stream
```
Each speaker gets its own coloured waveform lane, and the output lane overlays them. *hear speaker* plays one stream live. *separate every* and *context* are model options. On the shared T4, MossFormer2 needs about 1.5 s per window, so output is about 2–4 s behind the input; raise the hop if it falls behind.

**Benchmark results tab.** The *Benchmark results* tab shows every measured number (from `models/*/results/results.json` and `soft.json`, served by `/api/bench`): Krisp and synthetic WER, leak, SI-SDRi, latency, RTF, real-time OK, GPU memory, license, plus the soft-mode table and a short "which one to pick" guide. Click a column to sort; *Try* opens that model in the live tab.

**Metric cards: model vs STT.** The cards above the timeline are split so you can tell the two delays apart:
```
Session            state · audio in · who is speaking now
Model  (Diarizer / Separator / Extractor / VAD / ...)
                   waits for     audio the model needs before it can answer (chunk + look-ahead, window,
                                 or the re-run interval for offline models)
                   compute       time of one model step (or one re-run)
                   output behind how far the model output is behind the input, right now
STT · Whisper      compute       time of one Whisper call on the open window
                   behind input  audio received minus the end of the last transcribed audio
                   final after   words older than this stop changing
```
Live timers: the state card counts the run time; each group shows "re-running… 0.8 s" / "transcribing… 0.5 s" while a model re-run or a Whisper call is in progress, then "updated 0.4 s ago".
**Timing history** (bottom of the page) keeps every value of the run, not only the latest: a summary (count, mean, p50, p95, max) of the model's compute per step and output lag and of Whisper's compute per call and transcript lag, the warm-up times, two charts over audio time (compute in ms; behind the input in s; model solid, STT dashed; hover for values), every event in a table, and *Download CSV*. It stays after Stop until the next run.
The model and STT run in parallel on the same input; in a voice agent the delays add up only when the STT reads the model's output (*transcribe: the model output*).

The timeline shows the input, the model output, the target speaker's activity, and every speaker channel (diarizers). The metric cards show how far the output is behind the input and the compute time per step. After *Stop* you get players and downloads for the input and output, and the target segments.

Streaming models (`kind: stream`) answer chunk by chunk. Offline models (`kind: offline`) are re-run live (above), after each pause, or once at Stop.

## Add a model
Create `demo/adapters/<slug>.py` (the slug is the folder name under `models/`):
```python
META = {"name": "...", "kind": "stream" | "offline", "approach": "gate" | "extract" | ..., "device": "cuda" | "cpu",
        "gpu_mb": 1200, "latency": "1.04 s", "license": "...", "about": "...",
        "options": {"threshold": {"label": "...", "type": "number", "min": 0, "max": 1, "step": 0.05, "default": 0.5}}}

from _base import Base

class Adapter(Base):
    def __init__(self, device, threshold=0.5): ...          # options arrive as keyword arguments
    def offline(self, x): return {"audio": y}                 # offline models
    # streaming models: start(), push(x) -> {"t0", "audio", "frames"}, finish() -> {"segments", ...}
```
The result fields are listed in `demo/adapter_lib/_base.py` (shared helpers: `_generic.py` for common shapes, `_sortformer.py` for live Sortformer streaming). The adapter runs in the model's own venv with that folder as the working directory, so it can import the model's `*_lib.py`.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
