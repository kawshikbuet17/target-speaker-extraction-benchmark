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
        self.owner = None  # the Session that is running right now (the demo holds one model for all tabs)

    def busy_for(self, sess) -> str | None:
        """Error text if another tab/user is running the shared model now, else None."""
        o = self.owner
        if o is not None and o is not sess and (o.running or getattr(o, "warming", False)):
            return (f"Busy: another tab or user is running {self.info.get('name', self.slug)} right now. "
                    "The demo holds one model for everyone; try again when that run stops.")
        return None

    async def load(self, slug: str, device: str, options: dict | None = None):
        options = options or {}
        if self.worker and self.slug == slug and self.worker.device == device and self.options == options:
            return self.info
        await self.unload()
        if device == "cuda":  # refuse early instead of crashing halfway when the shared GPU is too full
            meta = next((r for r in registry() if r["slug"] == slug), {})
            need, free = meta.get("gpu_mb"), gpu_free_mb()
            if need and free is not None and free < 0.75 * need:
                raise RuntimeError(f"Not enough GPU memory for {meta.get('name', slug)}: it needs about {need / 1024:.1f} GB, "
                                   f"only {free / 1024:.1f} GB is free (other services and loaded models share this GPU). "
                                   "Press ⏏ Unload in other tabs, or pick a smaller model.")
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

    async def call(self, op: str, pcm=None, **kw):
        if not self.worker:
            raise RuntimeError("no model loaded")
        self.last_use = time.time()
        res, audio = await asyncio.to_thread(self.worker.request, op, pcm, **kw)
        if not res.get("ok"):
            err = str(res.get("error"))
            if "out of memory" in err.lower() or "CUDA error" in err:  # the worker is not safe to use any more
                name = self.info.get("name", self.slug)
                await self.unload()
                raise RuntimeError(f"{name} ran out of GPU memory and was unloaded (GPU free now: {gpu_free_mb()} MB). "
                                   f"Free memory (⏏ Unload in other tabs) and load it again. Details: {err[:160]}")
            raise RuntimeError(err)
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


def relabel(new: list, old: list | None) -> list:
    """Name-match a new diarization to a reference one: each new label takes the reference label it overlaps most
    (one-to-one, greedy by overlap time). Others keep their own label if free, else get the next free spkN."""
    if not new or not old:
        return new

    def ov(a, b):
        return sum(max(0.0, min(e1, e2) - max(s1, s2)) for s1, e1, l1 in new if l1 == a for s2, e2, l2 in old if l2 == b)

    nl, ol = list(dict.fromkeys(x[2] for x in new)), list(dict.fromkeys(x[2] for x in old))
    m, used = {}, set()
    for o, a, b in sorted(((ov(a, b), a, b) for a in nl for b in ol), key=lambda t: -t[0]):
        if o > 0 and a not in m and b not in used:
            m[a] = b
            used.add(b)
    taken, i = set(ol) | used, 0
    for a in nl:
        if a not in m:
            if a not in taken:
                m[a] = a
            else:
                while f"spk{i}" in taken or f"spk{i}" in nl:
                    i += 1
                m[a] = f"spk{i}"
            taken.add(m[a])
    return [[s, e, m[k]] for s, e, k in new]


class LabelMemory:
    """Vote history of speaker labels per 0.1 s over all re-runs. Its majority labelling is the reference for
    relabel(), so one odd run (a speaker split into fragments, or two speakers merged) can't flip the colours."""

    def __init__(self, dt: float = 0.1):
        self.dt, self.votes = dt, []

    def add(self, segs: list):
        for s, e, k in segs:
            for f in range(int(s / self.dt), int(np.ceil(e / self.dt))):
                while len(self.votes) <= f:
                    self.votes.append({})
                self.votes[f][k] = self.votes[f].get(k, 0) + 1

    def reference(self) -> list:
        out = []
        for f, v in enumerate(self.votes):
            if not v:
                continue
            k = max(v, key=v.get)
            if out and out[-1][2] == k and abs(out[-1][1] - f * self.dt) < 1e-6:
                out[-1][1] = round((f + 1) * self.dt, 3)
            else:
                out.append([round(f * self.dt, 3), round((f + 1) * self.dt, 3), k])
        return out

    def relabel(self, segs: list) -> list:
        segs = relabel(segs, self.reference())
        self.add(segs)
        return segs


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
        # "rolling": re-run the offline model on everything so far every roll_s (live view for offline diarizers)
        self.roll_s = 2.0
        self.roll_last = 0
        self.roll_task: asyncio.Task | None = None
        self.prev_spk = None
        self.roll_out = 0           # output samples already sent
        self.roll_win_s = 30.0      # re-run window (0 = everything so far)
        self.roll_acc: dict = {}    # merged speakers / segments / words of the live re-runs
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
        self.roll_s = max(0.5, float(m.get("roll_s", self.roll_s)))
        self.roll_win_s = max(0.0, float(m.get("roll_win_s", self.roll_win_s)))
        a = m.get("asr") or {}
        self.asr = {"on": bool(a.get("on", False)), "every": float(a.get("every", 1.0)), "hold": float(a.get("hold", 2.0)),
                    "source": a.get("source", "input"),
                    "options": {"model": a.get("model", "large-v3-turbo"), "language": a.get("language", "en"),
                                "beam": int(a.get("beam", 1))}}

    async def send(self, **ev):
        if getattr(self, "closed", False):
            return
        try:
            await self.ws.send_text(json.dumps(ev))
        except (WebSocketDisconnect, RuntimeError):  # the tab was closed: drop the message
            self.closed = True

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
        b = ACTIVE.busy_for(self)
        if b:
            raise RuntimeError(b)
        ACTIVE.owner = self
        self.running, self.inp, self.out, self.pending = True, [], np.zeros(0, np.float32), np.zeros(0, np.float32)
        self.t_start = time.time()
        self.n_in, self.seg_start, self.had_speech, self.silent, self.tasks = 0, 0, False, 0.0, []
        self.roll_last, self.roll_task, self.prev_spk, self.roll_out, self.roll_acc = 0, None, None, 0, {}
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
            elif self.mode == "rolling" and self.n_in - self.roll_last >= self.roll_s * SR \
                    and (self.roll_task is None or self.roll_task.done()):
                self.roll_last = self.n_in
                self.roll_task = asyncio.create_task(self._roll())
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
            t_asr = time.time()
            await self.send(type="tick", what="stt", state="start", window_s=round((end - start) / SR, 2))
            r = await ASR.transcribe(buf[start:end])
            asr_ms = round((time.time() - t_asr) * 1000, 1)
            t0 = start / SR
            words = [[w[0], round(w[1] + t0, 3), round(w[2] + t0, 3), w[3]] for w in r.get("words", [])]
            limit = end / SR if (final or force) else end / SR - self.asr["hold"]
            fin = [w for w in words if w[2] <= limit]
            part = [w for w in words if w[2] > limit]
            if fin:
                self.asr_committed = int(fin[-1][2] * SR)
            elif not words and (end - start) > self.asr["hold"] * SR:  # long stretch without words: skip it
                self.asr_committed = int(end - self.asr["hold"] * SR)
            await self.send(type="transcript", final=fin, partial=part, t=round(end / SR, 2), is_final=final,
                            compute_ms=asr_ms, window_s=round((end - start) / SR, 2), model=self.asr["options"]["model"])
        except Exception as e:
            await self.send(type="error", msg=f"live transcript: {e}")

    async def _roll(self):
        """Re-run the offline model on the last roll_win_s of audio (0 = everything so far). Results before the window
        are kept as they were; inside it they are replaced. Speaker labels stay stable (LabelMemory). Only the new
        part of the output audio is sent."""
        try:
            x = np.concatenate(self.inp) if self.inp else np.zeros(0, np.float32)
            if len(x) < SR // 2:
                return
            w0 = max(0, len(x) - int(self.roll_win_s * SR)) if self.roll_win_s > 0 else 0
            tw = w0 / SR
            t = time.time()
            await self.send(type="tick", what="model", state="start", window_s=round((len(x) - w0) / SR, 2))
            async with ACTIVE.lock:
                res, audio = await ACTIVE.call("offline", x[w0:], preview=True)
            ms = (time.time() - t) * 1000
            res = shift_times(res, tw)
            for tr in res.pop("tracks", None) or []:  # per-speaker files are written only by the final run at Stop
                (OUTS / f"{tr['file']}.wav").unlink(missing_ok=True)
            res.pop("sources", None)

            def merge(key, new, clip=True):  # keep what lies before the window, replace the rest
                kept = []
                for seg in self.roll_acc.get(key, []):
                    if seg[1] <= tw:
                        kept.append(seg)
                    elif clip and seg[0] < tw:
                        kept.append([seg[0], tw, *seg[2:]])
                self.roll_acc[key] = kept + list(new)
                return self.roll_acc[key]

            if res.get("speakers") is not None:
                if self.prev_spk is None:
                    self.prev_spk = LabelMemory()
                res["speakers"] = merge("speakers", self.prev_spk.relabel(res["speakers"]))
                end = len(x) / SR
                res["active"] = sorted({k for s, e, k in res["speakers"] if e >= end - 0.6}, key=str)
            if res.get("segments") is not None:
                res["segments"] = merge("segments", res["segments"])
            if res.get("words"):
                kept = [w for w in self.roll_acc.get("words", []) if w[3] is not None and w[3] <= tw]
                self.roll_acc["words"] = kept + res["words"]
                res["words"] = self.roll_acc["words"]
                res["transcript"] = " ".join(str(w[0]).strip() for w in res["words"])
            elif res.get("transcript") and w0 > 0:
                res["transcript"] = f"(last {self.roll_win_s:g} s) " + res["transcript"]
            res["step_ms"] = round(ms, 1)
            res["rolling"] = True
            res["window_s"] = round(len(x) / SR - tw, 2)
            if audio is not None and w0 + len(audio) > self.roll_out:
                a = max(self.roll_out, w0)
                res["t0"] = round(a / SR, 3)
                audio = audio[a - w0:]
                self.roll_out = a + len(audio)
            else:
                audio = None
            await self.handle_result(res, audio)
        except Exception as e:
            await self.send(type="error", msg=f"live re-run: {e}")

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
        try:
            await self._stop()
        finally:
            if ACTIVE.owner is self:
                ACTIVE.owner = None

    async def _stop(self):
        self.running = False
        x = np.concatenate(self.inp) if self.inp else np.zeros(0, np.float32)
        if self.asr_task and not self.asr_task.done():
            await self.asr_task
        if self.roll_task and not self.roll_task.done():
            await self.roll_task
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
            if res.get("speakers") and self.prev_spk:  # same colours as the live view
                old = res["speakers"]
                res["speakers"] = self.prev_spk.relabel(old)
                m = {o[2]: n[2] for o, n in zip(old, res["speakers"])}
                for tr in res.get("tracks") or []:
                    tr["label"] = m.get(tr["label"], tr["label"])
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


async def warmup(m: dict) -> dict:
    """One short pass through the loaded model (the same calls a real run makes) and through Whisper, so the first
    real chunks don't pay for CUDA init, kernel compiling or model loading. Errors are reported, not raised."""
    x = None
    if m.get("upload_id"):
        try:
            x = load_upload(m["upload_id"])[: 4 * SR]
        except Exception:
            x = None
    if x is None or len(x) < SR:
        x = (np.random.default_rng(0).standard_normal(4 * SR) * 0.003).astype(np.float32)  # quiet noise
    out = {"audio_s": round(len(x) / SR, 2)}

    def drop_tracks(res):
        for tr in res.get("tracks") or []:
            (OUTS / f"{tr['file']}.wav").unlink(missing_ok=True)

    t = time.time()
    try:
        if ACTIVE.info.get("kind") == "stream":
            await ACTIVE.call("start")
            step = int(0.2 * SR)
            for i in range(0, len(x), step):
                await ACTIVE.call("push", x[i:i + step])
            res, _ = await ACTIVE.call("finish")
        else:
            res, _ = await ACTIVE.call("offline", x, preview=True)
        drop_tracks(res)
        out.update(model_ok=True, model_s=round(time.time() - t, 2))
    except Exception as e:
        out.update(model_ok=False, model_s=round(time.time() - t, 2), model_error=str(e)[:200])
    a = m.get("asr") or {}
    if a.get("on"):
        opts = {"model": a.get("model", "large-v3-turbo"), "language": a.get("language", "en"), "beam": int(a.get("beam", 1))}
        t = time.time()
        try:
            out["stt_loaded"] = await ASR.ensure(opts)
            await ASR.transcribe(x[: 3 * SR])
            out.update(stt_ok=True, stt_s=round(time.time() - t, 2), stt_model=opts["model"])
        except Exception as e:
            out.update(stt_ok=False, stt_s=round(time.time() - t, 2), stt_error=str(e)[:200])
    return out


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
                if op in ("load", "unload", "enroll", "clear_enroll", "start", "play_file", "warmup") and ACTIVE.busy_for(s):
                    await s.send(type="error", msg=ACTIVE.busy_for(s))
                    continue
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
                            if ACTIVE.owner is s:
                                ACTIVE.owner = None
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
                elif op == "warmup":
                    s.warming, ACTIVE.owner = True, s
                    try:
                        res = await warmup(m)
                    finally:
                        s.warming = False
                        if ACTIVE.owner is s:
                            ACTIVE.owner = None
                    await s.send(type="warmed", model=ACTIVE.slug, **res)
                elif op == "unload":  # free the GPU: the model and the Whisper worker
                    name = ACTIVE.info.get("name", ACTIVE.slug)
                    await ACTIVE.unload()
                    had_asr = ASR.worker is not None
                    await ASR.unload()
                    await s.send(type="unloaded", msg=f"unloaded {name or 'the model'}" + (" and Whisper" if had_asr else "") +
                                 f"; GPU free: {gpu_free_mb()} MB")
            except Exception as e:
                await s.send(type="error", msg=str(e))
    except WebSocketDisconnect:
        pass
    finally:
        if play_task:
            play_task.cancel()
        s.closed = True
        for t in (s.roll_task, s.asr_task):
            if t and not t.done():
                t.cancel()
        s.running = False
        if ACTIVE.owner is s:  # tab closed mid-run: free the model for others
            ACTIVE.owner = None


app.mount("/", StaticFiles(directory=str(DEMO / "static"), html=True), name="static")
