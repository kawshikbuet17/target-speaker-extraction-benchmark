"""Shared results.json schema, writer and validator.

Every model writes models/<slug>/results/results.json:

{
  "schema_version": 1,
  "model": {"folder": "silero-vad", "name": "Silero VAD v6", "approach": "vad",
            "variants_tested": ["v6.2"], "params": 309633, "params_source": "measured" | "card" | null,
            "disk_size_mb": 2.2, "license": "MIT", "commercial": "yes" | "no" | "unclear"},
  "status": "done" | "blocked" | "skipped" | "docs-only",
  "status_reason": null | "...",
  "env": {device, gpu_name, cpu_name, precision, cpu_threads, versions{...}},
  "testset": {"name": "...", "manifest_sha256": "...", "n_items": 54, "timing_items": 6},
  "timing": {
    "load_time_s": 1.2,
    "mode": "offline" | "streaming",
    "repeats": 3, "warmup": 1,
    "total_audio_s": 120.0, "total_proc_s": 3.1, "rtf": 0.026, "rtfx": 38.7,
    "streaming": {"chunk_ms": 32, "lookahead_ms": 0, "algorithmic_latency_ms": 32,
                  "chunk_compute_ms": {"mean","p50","p95","max","n"},
                  "first_output_latency_ms": 35.0, "realtime_ok": true} | null
  },
  "memory": {"peak_gpu_mb", "gpu_baseline_mb", "peak_gpu_torch_allocated_mb", "peak_ram_mb"},
  "quality": {...written by scripts/score.py...},
  "not_measured": {"<field>": "<reason>"},
  "notes": ["..."]
}

Output files (in models/<slug>/outputs/, gitignored), per approach:
  extract        <id>.wav                 target estimate
  separate       <id>_s0.wav, <id>_s1.wav ... all streams (score.py picks)
  gate           <id>.json  {"segments": [[start, end], ...], "sr": 16000,
                             optional "frame_hop_s", "frame_prob": [...], "channel0_drift": ...}
  vad            <id>.json  {"segments": [[start, end], ...]}  (any-speaker speech)
  embedding      embeddings.npz  key = utterance id from trials list
  ts-asr         <id>.txt   target transcript
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path

SCHEMA_VERSION = 1
APPROACHES = {"extract", "separate", "gate", "vad", "embedding", "ts-asr", "enhance"}
STATUSES = {"done", "blocked", "skipped", "docs-only"}
NOT_MEASURED = "not measured"


def new_results(folder: str, name: str, approach: str, status: str = "done") -> dict:
    assert approach in APPROACHES, approach
    assert status in STATUSES, status
    return {
        "schema_version": SCHEMA_VERSION,
        "model": {"folder": folder, "name": name, "approach": approach, "variants_tested": [],
                  "params": None, "params_source": None, "disk_size_mb": None,
                  "license": None, "commercial": None},
        "status": status,
        "status_reason": None,
        "date": _dt.date.today().isoformat(),
        "env": {},
        "testset": {},
        "timing": {},
        "memory": {},
        "quality": {},
        "not_measured": {},
        "notes": [],
    }


def manifest_sha256(data_dir: str | Path) -> str:
    p = Path(data_dir) / "manifest.json"
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def validate(r: dict) -> list[str]:
    """Return a list of problems (empty = valid)."""
    errs = []
    for k in ["schema_version", "model", "status", "env", "timing", "memory", "quality", "not_measured", "notes"]:
        if k not in r:
            errs.append(f"missing key: {k}")
    if errs:
        return errs
    if r["schema_version"] != SCHEMA_VERSION:
        errs.append("bad schema_version")
    if r["status"] not in STATUSES:
        errs.append(f"bad status {r['status']}")
    m = r["model"]
    for k in ["folder", "name", "approach"]:
        if not m.get(k):
            errs.append(f"model.{k} missing")
    if m.get("approach") not in APPROACHES:
        errs.append(f"bad approach {m.get('approach')}")
    if m.get("params") is not None and m.get("params_source") not in {"measured", "card", "estimate"}:
        errs.append("params_source must be measured/card/estimate when params is set")
    if r["status"] == "done":
        t = r["timing"]
        if t.get("rtf") is None and "rtf" not in r["not_measured"]:
            errs.append("status done but no rtf and no not_measured.rtf reason")
    if r["status"] in {"blocked", "skipped"} and not r.get("status_reason"):
        errs.append("blocked/skipped needs status_reason")
    return errs


def save(r: dict, path: str | Path) -> None:
    errs = validate(r)
    if errs:
        raise ValueError("results.json invalid: " + "; ".join(errs))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(r, indent=2, ensure_ascii=False) + "\n")


def load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def merge_quality(path: str | Path, quality: dict) -> dict:
    r = load(path)
    r["quality"].update(quality)
    save(r, path)
    return r


def latency_text(t: dict) -> str:
    """Algorithmic latency as text: streaming chunk+lookahead, or the offline value/note."""
    s = t.get("streaming") or {}
    ms = s.get("algorithmic_latency_ms") if s else t.get("algorithmic_latency_ms")
    note = t.get("algorithmic_latency_note")
    if ms is None:
        return note or NOT_MEASURED
    txt = f"{ms / 1000:g} s" if ms >= 1000 else f"{ms:g} ms"
    return f"{txt} ({note})" if note else txt


def _fmt(v, nd=3):
    if v is None:
        return NOT_MEASURED
    if isinstance(v, float):
        if abs(v) < 1e-3 and v != 0:
            return f"{v:.{nd}g}"
        s = f"{v:.{nd}f}"
        return s.rstrip("0").rstrip(".") if "." in s else s
    return str(v)


def to_markdown(r: dict) -> str:
    """Small human-readable results.md."""
    m, t, mem, q, env = r["model"], r["timing"], r["memory"], r["quality"], r["env"]
    lines = [f"# Results: {m['name']}", "",
             f"- Status: {r['status']}" + (f" ({r['status_reason']})" if r.get("status_reason") else ""),
             f"- Device: {env.get('device')} ({env.get('gpu_name') or env.get('cpu_name')}), "
             f"precision {env.get('precision')}, CPU threads {env.get('cpu_threads')}",
             f"- Test set: {r.get('testset', {}).get('name')} ({r.get('testset', {}).get('n_items')} items, "
             f"manifest {r.get('testset', {}).get('manifest_sha256')})",
             f"- Variants tested: {', '.join(m.get('variants_tested') or []) or '-'}",
             f"- Params: {_fmt(m.get('params'))} ({m.get('params_source')})  Disk: {_fmt(m.get('disk_size_mb'))} MB",
             "", "## Speed and memory", "", "| Metric | Value |", "|---|---|"]
    rows = [("Load time (s)", t.get("load_time_s")), ("Mode", t.get("mode")),
            ("Audio (s, timing subset)", t.get("total_audio_s")), ("Processing (s, median of 3)", t.get("total_proc_s")),
            ("RTF", t.get("rtf")), ("RTFx", t.get("rtfx"))]
    if not t.get("streaming"):
        rows.append(("Algorithmic latency", latency_text(t)))
    s = t.get("streaming") or {}
    if s:
        c = s.get("chunk_compute_ms") or {}
        rows += [("Chunk (ms)", s.get("chunk_ms")), ("Lookahead (ms)", s.get("lookahead_ms")),
                 ("Algorithmic latency (ms)", s.get("algorithmic_latency_ms")),
                 ("Chunk compute mean/p50/p95/max (ms)",
                  " / ".join(_fmt(c.get(k)) for k in ["mean", "p50", "p95", "max"])),
                 ("First-output latency (ms)", s.get("first_output_latency_ms")),
                 ("Real-time OK (p95 < chunk)", s.get("realtime_ok"))]
    rows += [("Peak GPU mem (MB)", mem.get("peak_gpu_mb")), ("Peak RAM (MB)", mem.get("peak_ram_mb"))]
    lines += [f"| {k} | {_fmt(v)} |" for k, v in rows]
    if q:
        lines += ["", "## Quality", ""]
        if q.get("whisper_reference"):
            w = q["whisper_reference"]
            lines += [f"Whisper reference: faster-whisper {w.get('model')}, beam {w.get('beam_size')}, "
                      f"temperature {w.get('temperature')}, on {w.get('device')} (see parent README).", ""]
        lines += ["| Metric | Value |", "|---|---|"]
        for k, v in _flatten({k: v for k, v in q.items() if k != "whisper_reference"}).items():
            lines.append(f"| {k} | {_fmt(v)} |")
    if r.get("not_measured"):
        lines += ["", "## Not measured", ""] + [f"- {k}: {v}" for k, v in r["not_measured"].items()]
    if r.get("notes"):
        lines += ["", "## Notes", ""] + [f"- {n}" for n in r["notes"]]
    return "\n".join(lines) + "\n"


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        elif isinstance(v, list):
            continue
        else:
            out[key] = v
    return out


def write_all(r: dict, results_dir: str | Path) -> None:
    results_dir = Path(results_dir)
    save(r, results_dir / "results.json")
    (results_dir / "results.md").write_text(to_markdown(r))
