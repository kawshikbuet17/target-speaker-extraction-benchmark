#!/usr/bin/env python
"""Demo UI server: pick a model, give an enrollment, stream the mic (or a file) and watch the output live.

Run:  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<gpu> demo/run.sh   (see demo/README.md for HTTPS + token)
"""
from __future__ import annotations

import ast
import asyncio
import base64
import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from combo import COMBOS, ComboWorker, combo_meta, installed as combo_installed
from workers import ROOT, Worker

DEMO = ROOT / "demo"
SR = 16000
UPLOADS = DEMO / "sessions" / "uploads"
OUTS = DEMO / "sessions" / "out"
for d in (UPLOADS, OUTS, DEMO / "logs"):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI()
TOKEN = os.environ.get("DEMO_TOKEN") or None


@app.middleware("http")
async def auth(request, call_next):
    """Access token (required when the demo listens beyond localhost): open /?token=... once, a cookie keeps it."""
    if TOKEN is None:
        return await call_next(request)
    if request.query_params.get("token") == TOKEN:
        resp = await call_next(request)
        resp.set_cookie("demo_token", TOKEN, httponly=True, secure=request.url.scheme == "https", samesite="strict")
        return resp
    if request.cookies.get("demo_token") != TOKEN:
        return JSONResponse({"error": "open the page with ?token=<DEMO_TOKEN>"}, status_code=401)
    return await call_next(request)


# ---------------------------------------------------------------- model registry
def _shared_options() -> dict:
    """Option sets defined as plain dict literals in adapter_lib/_generic.py (GATE_OPTIONS, EMBED_OPTIONS, ...)."""
    out = {}
    for node in ast.parse((DEMO / "adapter_lib" / "_generic.py").read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", "").endswith("_OPTIONS"):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


def _meta(path: Path) -> dict:
    """Read the adapter's module-level META dict without importing it (adapters need the model's venv).
    META may only use literals and the shared *_OPTIONS dicts."""
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "META" for t in node.targets):
            code = compile(ast.Expression(node.value), str(path), "eval")
            return eval(code, {"__builtins__": {}}, _shared_options())
    return {}


def norm_modes(m: dict) -> dict:
    """Which UI modes a model supports, and the option values each mode forces.
    hard = with an enrollment (target speaker); soft = no reference, speakers found automatically.
    Default: VAD / enhancement work in both (they ignore speakers); separation is soft; the rest is hard."""
    modes = m.get("modes")
    if isinstance(modes, dict):
        return modes
    ap = m.get("approach")
    if ap in ("vad", "enhance"):
        return {"hard": {}, "soft": {}}
    if ap == "separate":
        return {"soft": {}}
    return {"hard": {}}


def registry() -> list[dict]:
    plan = {e["folder"]: e for e in json.loads((ROOT / "models" / "plan.json").read_text())["models"]}
    out = []
    for f in sorted((DEMO / "adapters").glob("*.py")):
        if f.name.startswith("_"):
            continue
        slug = f.stem
        m = _meta(f)
        res = ROOT / "models" / slug / "results" / "results.json"
        key = None
        if res.exists():
            q = json.loads(res.read_text()).get("quality") or {}
            for k in ("wer_real_gated", "wer_real_processed", "wer_real_tsasr"):
                if q.get(k) is not None:
                    key = f"Krisp WER {q[k] * 100:.1f}%"
                    break
        m["modes"] = norm_modes(m)
        out.append({"slug": slug, "row": plan.get(slug, {}).get("nn"), **m, "benchmark": key,
                    "installed": (ROOT / "models" / slug / ".venv" / "bin" / "python").exists()})
    for slug in COMBOS:  # two models run together as one (diarizer + extractor), see demo/combo.py
        out.append({"slug": slug, "row": None, **combo_meta(slug), "benchmark": None, "installed": combo_installed(slug)})
    return sorted(out, key=lambda r: (r.get("row") or "99", r["slug"]))


def gpu_free_mb() -> int | None:
    """Free memory of the first visible GPU (the shell's CUDA_VISIBLE_DEVICES decides which one)."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    try:
        q = ["nvidia-smi", "--query-gpu=index,pci.bus_id,memory.free", "--format=csv,noheader,nounits"]
        rows = [r.split(", ") for r in subprocess.check_output(q, text=True).strip().splitlines()]
        if os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID":
            rows.sort(key=lambda r: r[1])
        if vis:
            rows = [rows[int(vis.split(",")[0])]]
        return int(rows[0][2])
    except Exception:
        return None


@app.get("/api/models")
def api_models():
    return {"models": registry(), "gpu_free_mb": gpu_free_mb(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}


# ---------------------------------------------------------------- benchmark results (Benchmark tab)
def _first(q: dict, keys):
    for k in keys:
        if q.get(k) is not None:
            return q[k]
    return None


def _bench_row(res: Path) -> dict:
    r = json.loads(res.read_text())
    m, t, q, mem = r.get("model") or {}, r.get("timing") or {}, r.get("quality") or {}, r.get("memory") or {}
    st = t.get("streaming") or {}
    tf = q.get("target_frames_real") or {}
    sf_ = q.get("speech_frames_real") or {}
    return {
        "approach": m.get("approach"), "params": m.get("params"), "license": m.get("license"), "commercial": m.get("commercial"),
        "status": r.get("status"), "status_reason": r.get("status_reason"),
        "device": (r.get("env") or {}).get("device"), "precision": (r.get("env") or {}).get("precision"),
        "mode": t.get("mode"), "rtf": t.get("rtf"),
        "latency_ms": st.get("algorithmic_latency_ms") if st else t.get("algorithmic_latency_ms"),
        "latency_note": None if st else t.get("algorithmic_latency_note"),
        "chunk_p95_ms": (st.get("chunk_compute_ms") or {}).get("p95") if st else None,
        "realtime_ok": st.get("realtime_ok") if st else None,
        "gpu_mb": mem.get("peak_gpu_mb"), "ram_mb": mem.get("peak_ram_mb"),
        "wer_real": _first(q, ["wer_real_gated", "wer_real_processed", "wer_real_tsasr"]),
        "wer_syn": _first(q, ["wer_synthetic_gated", "wer_synthetic_processed", "wer_synthetic_tsasr"]),
        "wer_real_raw": q.get("wer_real_raw"), "wer_syn_raw": q.get("wer_synthetic_raw"),
        "sisdri": q.get("si_sdri_db"),
        "leak": _first(q, ["leaked_words_per_min_gated", "leaked_words_per_min_processed", "leaked_words_per_min_tsasr"]),
        "leak_raw": q.get("leaked_words_per_min_raw"),
        "target_f1": tf.get("f1"), "speech_f1": sf_.get("f1"), "eer": q.get("eer"),
    }


@app.get("/api/bench")
def api_bench():
    plan = json.loads((ROOT / "models" / "plan.json").read_text())["models"]
    summ = {}
    sp = ROOT / "results" / "summary.csv"
    if sp.exists():
        import csv
        summ = {r["folder"]: r for r in csv.DictReader(open(sp))}
    adapters = {f.stem for f in (DEMO / "adapters").glob("*.py") if not f.name.startswith("_")}
    hard = []
    extra = [{"nn": None, "folder": f, "xlsx_name": None, "status": "done"} for f in ("mossformer2-ss-16k", "sepformer-whamr16k")]
    for p in plan + extra:
        f = p["folder"]
        s = summ.get(f, {})
        row = {"nn": p.get("nn"), "slug": f, "name": s.get("model") or p.get("xlsx_name") or f, "key_metric": s.get("key_metric"),
               "status": s.get("status") or p.get("status"), "in_demo": f in adapters, "extra": p.get("nn") is None}
        res = ROOT / "models" / f / "results" / "results.json"
        if res.exists():
            row.update({k: v for k, v in _bench_row(res).items() if v is not None or k not in row})
            if not row.get("name") or row["name"] == f:
                row["name"] = json.loads(res.read_text())["model"].get("name") or f
        hard.append(row)
    soft = []
    for slug, base in [(f, ROOT / "models" / f) for f in ("tiger", "pyannote-separation-ami", "mossformer2-ss-16k", "sepformer-whamr16k")] + \
                      [(c, DEMO / "bench" / c) for c in COMBOS]:
        p = base / "results" / "soft.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        q = d.get("quality") or {}
        tj = base / "results" / "timing.json"
        rtf = json.loads(tj.read_text()).get("rtf") if tj.exists() else next((h.get("rtf") for h in hard if h["slug"] == slug), None)
        soft.append({"slug": slug, "name": d.get("name") or slug, "in_demo": slug in adapters or slug in COMBOS, "rtf": rtf,
                     **{k: q.get(k) for k in ("streams_mean_synthetic", "streams_mean_real", "count_exact_synthetic", "count_exact_real",
                                              "all_speaker_si_sdri_db", "wer_synthetic_oracle", "wer_synthetic_blind",
                                              "wer_real_oracle", "wer_real_blind", "wer_real_raw", "wer_synthetic_raw",
                                              "blind_is_oracle_rate")}})
    return {"hard": hard, "soft": soft, "gpu": "Tesla T4 (shared, often thermally throttled)",
            "testset": "tsebench-v1: 24 synthetic LibriSpeech mixtures + 10 real Krisp calls"}


# ---------------------------------------------------------------- uploads
def decode_to_16k(src: Path, dst: Path):
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1", "-ar", str(SR),
                    "-c:a", "pcm_f32le", str(dst)], check=True)


def peaks(x: np.ndarray, n: int = 2000) -> list:
    if len(x) == 0:
        return []
    step = max(1, len(x) // n)
    m = np.abs(x[: len(x) // step * step]).reshape(-1, step).max(axis=1)
    return np.round(m, 3).tolist()


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...)):
    uid = uuid.uuid4().hex[:12]
    raw = UPLOADS / f"{uid}.src"
    with open(raw, "wb") as f:
        shutil.copyfileobj(file.file, f)
    wav = UPLOADS / f"{uid}.wav"
    try:
        decode_to_16k(raw, wav)
    except subprocess.CalledProcessError:
        return JSONResponse({"error": "could not decode audio"}, status_code=400)
    finally:
        raw.unlink(missing_ok=True)
    x, _ = sf.read(wav, dtype="float32")
    return {"id": uid, "name": file.filename, "duration": round(len(x) / SR, 2), "peaks": peaks(x)}


@app.get("/api/audio/{kind}/{uid}.wav")
def api_audio(kind: str, uid: str):
    base = {"upload": UPLOADS, "out": OUTS}.get(kind)
    p = (base / f"{uid}.wav") if base else None
    if p is None or not p.exists() or not uid.replace("_", "").isalnum():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(p, media_type="audio/wav")


def load_upload(uid: str) -> np.ndarray:
    if not uid.isalnum():
        raise ValueError("bad id")
    x, _ = sf.read(UPLOADS / f"{uid}.wav", dtype="float32")
    return x


# ---------------------------------------------------------------- one active model
class Active:
    def __init__(self):
        self.worker: Worker | None = None
        self.slug = None
        self.info = {}
        self.options = {}
        self.last_use = time.time()
        self.lock = asyncio.Lock()

    async def load(self, slug: str, device: str, options: dict | None = None):
        options = options or {}
        if self.worker and self.slug == slug and self.worker.device == device and self.options == options:
            return self.info
        await self.unload()
        w = ComboWorker(slug, device) if slug in COMBOS else Worker(slug, device)
        res, _ = await asyncio.to_thread(w.request, "load", None, options=options)
        if not res.get("ok"):
            w.close()
            raise RuntimeError(res.get("error"))
        self.worker, self.slug, self.info, self.options = w, slug, res.get("info", {}), options
        self.last_use = time.time()
        return self.info

    async def unload(self):
        if self.worker:
            await asyncio.to_thread(self.worker.close)
        self.worker, self.slug, self.info, self.options = None, None, {}, {}

    async def call(self, op: str, pcm=None):
        if not self.worker:
            raise RuntimeError("no model loaded")
        self.last_use = time.time()
        res, audio = await asyncio.to_thread(self.worker.request, op, pcm)
        if not res.get("ok"):
            raise RuntimeError(res.get("error"))
        return res, audio


ACTIVE = Active()


class Asr:
    """Shared Whisper worker for the live transcript (eval/.venv); loaded on first use, unloaded when idle."""

    def __init__(self):
        self.worker, self.options, self.last_use = None, None, time.time()
        self.lock = asyncio.Lock()

    async def ensure(self, options: dict, device: str = "cuda"):
        async with self.lock:
            if self.worker and self.options == options:
                return False
            if self.worker:
                await asyncio.to_thread(self.worker.close)
            w = Worker("whisper", device, python=ROOT / "eval" / ".venv" / "bin" / "python", cwd=ROOT / "eval",
                       adapter=DEMO / "asr" / "whisper_asr.py")
            res, _ = await asyncio.to_thread(w.request, "load", None, options=options)
            if not res.get("ok"):
                w.close()
                raise RuntimeError("whisper: " + str(res.get("error")))
            self.worker, self.options = w, options
            return True

    async def transcribe(self, x: np.ndarray) -> dict:
        self.last_use = time.time()
        res, _ = await asyncio.to_thread(self.worker.request, "offline", x)
        if not res.get("ok"):
            raise RuntimeError("whisper: " + str(res.get("error")))
        return res

    async def unload(self):
        if self.worker:
            await asyncio.to_thread(self.worker.close)
        self.worker, self.options = None, None


ASR = Asr()


def shift_times(res: dict, t0: float) -> dict:
    """Move a span's result to absolute time (the span started at t0 s)."""
    if not t0:
        return res
    r = dict(res)
    if r.get("segments"):
        r["segments"] = [[round(s + t0, 3), round(e + t0, 3)] for s, e in r["segments"]]
    if r.get("speakers"):
        r["speakers"] = [[round(s + t0, 3), round(e + t0, 3), k] for s, e, k in r["speakers"]]
    if r.get("words"):
        r["words"] = [[w[0], w[1], None if w[2] is None else round(w[2] + t0, 3), None if w[3] is None else round(w[3] + t0, 3)]
                      for w in r["words"]]
    for k in ("frames", "sim"):
        if r.get(k):
            r[k] = {**r[k], "t0": round(r[k].get("t0", 0) + t0, 3)}
    return r
IDLE_MIN = float(os.environ.get("DEMO_IDLE_MIN", "15"))  # unload an unused model after this many minutes (0 = never)


@app.on_event("startup")
async def _idle_unloader():
    async def loop():
        while True:
            await asyncio.sleep(30)
            if IDLE_MIN > 0 and ACTIVE.worker and time.time() - ACTIVE.last_use > IDLE_MIN * 60:
                await ACTIVE.unload()
            if IDLE_MIN > 0 and ASR.worker and time.time() - ASR.last_use > IDLE_MIN * 60:
                await ASR.unload()

    asyncio.create_task(loop())


@app.on_event("shutdown")
async def _shutdown():
    await ACTIVE.unload()
    await ASR.unload()


@app.get("/api/active")
def api_active():
    return {"model": ACTIVE.slug, "options": ACTIVE.options, "info": ACTIVE.info,
            "idle_s": round(time.time() - ACTIVE.last_use) if ACTIVE.worker else None, "idle_unload_min": IDLE_MIN}


def b64(a: np.ndarray | None) -> str | None:
    if a is None or len(a) == 0:
        return None
    return base64.b64encode((np.clip(a, -1, 1) * 32767).astype("<i2").tobytes()).decode()


class Session:
    """One recording / playback run on the WebSocket."""

    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.running = False
        self.inp: list[np.ndarray] = []
        self.out = np.zeros(0, np.float32)
        self.t_start = 0.0
        self.pending = np.zeros(0, np.float32)
        self.push_ms = 200
        # pause-triggered processing for offline models
        self.mode = "pause"          # "pause": run the model after each pause; "stop": run once at Stop
        self.pause_s = 1.5
        self.silence_db = -45.0
        self.n_in = 0                # samples received
        self.seg_start = 0           # first sample not yet processed
        self.had_speech = False
        self.silent = 0.0            # current silence run (s)
        self.tasks: list[asyncio.Task] = []
        self.acc = {"segments": [], "speakers": [], "words": [], "transcript": []}
        # live transcript
        self.asr = {"on": False}
        self.n_total = 0
        self.asr_committed = 0
        self.asr_last = 0
        self.asr_task: asyncio.Task | None = None

    def configure(self, m: dict):
        self.push_ms = float(m.get("push_ms", self.push_ms))
        self.mode = m.get("process_on", self.mode)
        self.pause_s = float(m.get("pause_s", self.pause_s))
        self.silence_db = float(m.get("silence_db", self.silence_db))
        a = m.get("asr") or {}
        self.asr = {"on": bool(a.get("on", False)), "every": float(a.get("every", 1.0)), "hold": float(a.get("hold", 2.0)),
                    "source": a.get("source", "input"),
                    "options": {"model": a.get("model", "large-v3-turbo"), "language": a.get("language", "en"),
                                "beam": int(a.get("beam", 1))}}

    async def send(self, **ev):
        await self.ws.send_text(json.dumps(ev))

    def place_output(self, t0: float, a: np.ndarray):
        i0 = int(round(t0 * SR))
        need = i0 + len(a)
        if len(self.out) < need:
            self.out = np.pad(self.out, (0, need - len(self.out)))
        self.out[i0:need] = a

    async def handle_result(self, res: dict, audio, final=False):
        ev = {k: v for k, v in res.items() if k not in ("ok", "op")}
        for t in ev.get("tracks") or []:  # per-speaker wavs written by the worker
            t["url"] = f"/api/audio/out/{t['file']}.wav"
        if audio is not None and len(audio):
            t0 = res.get("t0", 0.0)
            self.place_output(t0, audio)
            ev["audio_b64"] = b64(audio)
        ev["wall_s"] = round(time.time() - self.t_start, 3)
        await self.send(type="final" if final else "result", **ev)

    async def start(self):
        self.running, self.inp, self.out, self.pending = True, [], np.zeros(0, np.float32), np.zeros(0, np.float32)
        self.t_start = time.time()
        self.n_in, self.seg_start, self.had_speech, self.silent, self.tasks = 0, 0, False, 0.0, []
        self.n_total, self.asr_committed, self.asr_last, self.asr_task = 0, 0, 0, None
        if self.asr["on"]:
            if not ASR.worker or ASR.options != self.asr["options"]:
                await self.send(type="status", msg=f"loading Whisper {self.asr['options']['model']} for the live transcript ...")
            await ASR.ensure(self.asr["options"])
        self.acc = {"segments": [], "speakers": [], "words": [], "transcript": []}
        if ACTIVE.info.get("kind") == "stream":
            res, audio = await ACTIVE.call("start")
            await self.handle_result(res, audio)

    async def feed(self, x: np.ndarray):
        self.inp.append(x)
        self.n_total += len(x)
        self._maybe_asr()
        if ACTIVE.info.get("kind") != "stream":
            self.n_in += len(x)
            if self.mode == "pause":
                self._track_pause(x)
            return
        self.pending = np.concatenate([self.pending, x])
        step = int(SR * max(0.02, self.push_ms / 1000))
        while len(self.pending) >= step:
            chunk, self.pending = self.pending[:step], self.pending[step:]
            res, audio = await ACTIVE.call("push", chunk)
            await self.handle_result(res, audio)

    # ------------------------------------------------------------ live transcript
    def _asr_audio(self) -> np.ndarray:
        if self.asr["source"] == "output" and len(self.out):
            return self.out
        return np.concatenate(self.inp) if self.inp else np.zeros(0, np.float32)

    def _maybe_asr(self):
        if not self.asr["on"] or not ASR.worker or (self.asr_task and not self.asr_task.done()):
            return
        if self.n_total - self.asr_last >= self.asr["every"] * SR:
            self.asr_last = self.n_total
            self.asr_task = asyncio.create_task(self._asr_tick(final=False))

    async def _asr_tick(self, final: bool):
        """Transcribe the open (not yet final) part; words older than `hold` s become final, the rest stay partial."""
        try:
            buf = self._asr_audio()
            end = len(buf)
            start = min(self.asr_committed, end)
            force = (end - start) > 25 * SR  # keep the window short: finalize everything in a long window
            if end - start < SR // 5:
                if final:
                    await self.send(type="transcript", final=[], partial=[], t=round(end / SR, 2), is_final=True)
                return
            r = await ASR.transcribe(buf[start:end])
            t0 = start / SR
            words = [[w[0], round(w[1] + t0, 3), round(w[2] + t0, 3), w[3]] for w in r.get("words", [])]
            limit = end / SR if (final or force) else end / SR - self.asr["hold"]
            fin = [w for w in words if w[2] <= limit]
            part = [w for w in words if w[2] > limit]
            if fin:
                self.asr_committed = int(fin[-1][2] * SR)
            elif not words and (end - start) > self.asr["hold"] * SR:  # long stretch without words: skip it
                self.asr_committed = int(end - self.asr["hold"] * SR)
            await self.send(type="transcript", final=fin, partial=part, t=round(end / SR, 2), is_final=final)
        except Exception as e:
            await self.send(type="error", msg=f"live transcript: {e}")

    def _track_pause(self, x: np.ndarray):
        """Energy-based end-of-speech detection in 20 ms frames; on a long enough pause, process the speech so far."""
        fr = int(0.02 * SR)
        for i in range(0, len(x) - fr + 1, fr):
            rms = float(np.sqrt(np.mean(x[i:i + fr] ** 2)) + 1e-9)
            if 20 * np.log10(rms) > self.silence_db:
                self.had_speech, self.silent = True, 0.0
            else:
                self.silent += 0.02
        if self.had_speech and self.silent >= self.pause_s:
            a, b = self.seg_start, self.n_in
            self.seg_start, self.had_speech, self.silent = b, False, 0.0
            self.tasks.append(asyncio.create_task(self._process_span(a, b)))

    async def _process_span(self, a: int, b: int, final: bool = False):
        x = np.concatenate(self.inp)[a:b] if self.inp else np.zeros(0, np.float32)
        if len(x) < SR // 4:
            return
        t0 = a / SR
        await self.send(type="processing", s=round(t0, 2), e=round(b / SR, 2),
                        msg=f"pause found: running the model on {t0:.1f}-{b / SR:.1f} s")
        async with ACTIVE.lock:
            res, audio = await ACTIVE.call("offline", x)
        res = shift_times(res, t0)
        res["t0"] = round(t0, 3)
        for k in ("segments", "speakers", "words", "tracks"):
            self.acc.setdefault(k, [])
            self.acc[k] += res.get(k) or []
        if res.get("transcript"):
            self.acc["transcript"].append(res["transcript"])
        res.pop("sources", None)
        await self.handle_result(res, audio)

    async def stop(self):
        if not self.running:
            return
        self.running = False
        x = np.concatenate(self.inp) if self.inp else np.zeros(0, np.float32)
        if self.asr_task and not self.asr_task.done():
            await self.asr_task
        if ACTIVE.info.get("kind") != "stream" and self.mode == "pause":
            if self.seg_start < len(x):
                self.tasks.append(asyncio.create_task(self._process_span(self.seg_start, len(x))))
            for t in self.tasks:
                await t
            res = {"segments": self.acc["segments"], "speakers": self.acc["speakers"], "words": self.acc["words"],
                   "tracks": self.acc.get("tracks"),
                   "transcript": " ".join(self.acc["transcript"]) or None, "mode": "pause"}
            await self.handle_result({k: v for k, v in res.items() if v}, None, final=True)
            await self._save(x)
            return
        if ACTIVE.info.get("kind") == "stream":
            if len(self.pending):
                res, audio = await ACTIVE.call("push", self.pending)
                await self.handle_result(res, audio)
            res, audio = await ACTIVE.call("finish")
        else:
            await self.send(type="status", msg=f"running {ACTIVE.info.get('name', ACTIVE.slug)} on {len(x) / SR:.1f} s ...")
            t = time.time()
            res, audio = await ACTIVE.call("offline", x)
            res["proc_s"] = round(time.time() - t, 2)
            if audio is not None:
                self.out = np.zeros(0, np.float32)
                res["t0"] = 0.0
        await self.handle_result(res, audio, final=True)
        await self._save(x)

    async def _save(self, x: np.ndarray):
        if self.asr["on"] and ASR.worker:  # final transcript pass, after the model's result (so "output" is complete)
            await self._asr_tick(final=True)
        sid = uuid.uuid4().hex[:12]
        sf.write(UPLOADS / f"{sid}_in.wav", x, SR)
        if len(self.out):
            y = self.out[: len(x)] if len(x) else self.out
            sf.write(OUTS / f"{sid}.wav", np.pad(y, (0, max(0, len(x) - len(y)))), SR)
        await self.send(type="saved", input_url=f"/api/audio/upload/{sid}_in.wav",
                        output_url=f"/api/audio/out/{sid}.wav" if len(self.out) else None, duration=round(len(x) / SR, 2))


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    if TOKEN is not None and ws.cookies.get("demo_token") != TOKEN:
        await ws.close(code=4401)
        return
    await ws.accept()
    s = Session(ws)
    play_task = None
    try:
        while True:
            msg = await ws.receive()
            if msg.get("bytes") is not None:  # live mic: float32 16 kHz little-endian
                if s.running:
                    await s.feed(np.frombuffer(msg["bytes"], dtype="<f4").astype(np.float32))
                continue
            if msg.get("text") is None:
                if msg.get("type") == "websocket.disconnect":
                    break
                continue
            m = json.loads(msg["text"])
            op = m.get("op")
            try:
                if op == "load":
                    await s.send(type="status", msg=f"loading {m['model']} on {m.get('device', 'cuda')} ...")
                    info = await ACTIVE.load(m["model"], m.get("device", "cuda"), m.get("options"))
                    await s.send(type="loaded", model=m["model"], info=info)
                elif op == "clear_enroll":
                    await ACTIVE.call("clear_enroll")
                    await s.send(type="enrolled", enroll_s=0, cleared=True)
                elif op == "enroll":
                    x = load_upload(m["upload_id"])
                    res, _ = await ACTIVE.call("enroll", x)
                    await s.send(type="enrolled", **{k: v for k, v in res.items() if k not in ("ok", "op")})
                elif op == "start":
                    s.configure(m)
                    await s.start()
                    await s.send(type="started")
                elif op == "stop":
                    if play_task:
                        play_task.cancel()
                        play_task = None
                    await s.stop()
                elif op == "play_file":  # stream an uploaded file through the model in real time (or as fast as possible)
                    x = load_upload(m["upload_id"])
                    speed = float(m.get("speed", 1.0))  # 1 = real time, 2 = twice as fast, 0 = as fast as possible
                    s.configure(m)

                    async def play():
                        try:
                            await _play()
                        except asyncio.CancelledError:
                            raise
                        except Exception as e:  # report instead of leaving the browser waiting
                            s.running = False
                            await s.send(type="error", msg=str(e))

                    async def _play():
                        await s.start()
                        await s.send(type="started", source="file")
                        n = int(0.04 * SR)
                        t0 = time.time()
                        for i in range(0, len(x), n):
                            c = x[i:i + n]
                            await s.feed(c)
                            await s.send(type="input", t0=round(i / SR, 3), peak=round(float(np.abs(c).max()), 3))
                            if speed > 0:
                                await asyncio.sleep(max(0.0, t0 + (i + n) / SR / speed - time.time()))
                        await s.stop()

                    play_task = asyncio.create_task(play())
                elif op == "unload":
                    await ACTIVE.unload()
                    await s.send(type="status", msg="model unloaded")
            except Exception as e:
                await s.send(type="error", msg=str(e))
    except WebSocketDisconnect:
        pass
    finally:
        if play_task:
            play_task.cancel()


app.mount("/", StaticFiles(directory=str(DEMO / "static"), html=True), name="static")
