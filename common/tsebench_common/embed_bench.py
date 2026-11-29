"""Shared benchmark for speaker-embedding models.

Quality: embed data/embed (160 clean utterances) and data/embed_hard (enrollments + mixture crops);
scripts/score.py turns outputs/embeddings.npz into EER / minDCF.
Timing: RTF = extraction time per second of audio, median of `repeats` passes over the clean utterances
(one call per utterance, 3-8 s each).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from . import audio, bench, results
from .device import env_info
from .testset import TestSet
from .timing import Timer


class Utt:
    def __init__(self, root: Path, uid: str, sub: str, sr: int):
        self.id = uid
        self.path = root / sub / f"{uid}.wav"
        self.wav, _ = audio.load(self.path, sr)
        self.duration = len(self.wav) / sr


def run(args, folder: str, name: str, load: Callable[[], object], embed: Callable[[object, np.ndarray], np.ndarray],
        device: str, threads, precision: str = "fp32", sr: int = 16000, variant: str = "",
        license: str = "", commercial: str = "unclear", disk_paths=None, libs=None, notes=None,
        params_fn: Callable[[object], int] | None = None) -> dict:
    """args needs: testset, out, outputs, limit, repeats, and optional no_quality."""
    ts = TestSet(args.testset)
    no_quality = getattr(args, "no_quality", False)
    lines = [l for l in (ts.root / ts.meta["embed_utts"]).read_text().split("\n") if l.strip()]
    utts = [Utt(ts.root, l.split()[0], "embed", sr) for l in lines]
    utts = utts[: args.limit] if args.limit else utts
    outs = Path(args.outputs)
    outs.mkdir(parents=True, exist_ok=True)

    mon = bench.MemoryMonitor(device).start()
    with Timer() as tl:
        model = load()
    load_s = tl.elapsed
    embs = {}

    def process(u):
        embs[u.id] = np.asarray(embed(model, u.wav), dtype=np.float32).ravel()

    timing = bench.run(process, [] if no_quality else utts, utts, repeats=args.repeats)
    hard = ts.root / "embed_hard" / "utts.txt"
    if hard.exists() and not no_quality:
        for l in hard.read_text().split("\n"):
            if l.strip():
                u = Utt(ts.root, l.split()[0], "embed_hard", sr)
                process(u)
    timing["load_time_s"] = round(load_s, 3)
    timing["algorithmic_latency_ms"] = None
    timing["algorithmic_latency_note"] = "segment length, 3-8 s here"
    timing["note"] = "RTF = extraction time per second of audio over clean utterances of 3-8 s (one call each)"
    mem = mon.stop()
    if not no_quality:
        np.savez(outs / "embeddings.npz", **embs)

    r = results.new_results(folder, name, "embedding")
    p = params_fn(model) if params_fn else bench.count_params(model)
    r["model"].update(variants_tested=[variant] if variant else [], params=p,
                      params_source="measured" if p else None,
                      disk_size_mb=bench.disk_size_mb(disk_paths) if disk_paths else None,
                      license=license, commercial=commercial)
    r["env"] = env_info(device, precision, threads, libs or ["torch", "torchaudio", "numpy"])
    r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(args.testset),
                    "n_items": len(utts), "timing_items": len(utts)}
    r["timing"] = timing
    r["memory"] = mem
    dim = next(iter(embs.values())).shape[0] if embs else None
    r["notes"] = [f"Embedding dim {dim}. Cosine scoring, no score normalization."] + list(notes or [])
    if no_quality:
        r["not_measured"] = {"quality": "timing-only run (--no-quality); quality is in the GPU run"}
    results.write_all(r, args.out)
    print(json.dumps({k: timing[k] for k in ["rtf", "rtfx", "load_time_s"]}), json.dumps(mem), p)
    return r


def add_args(p):
    p.add_argument("--no-quality", action="store_true", help="timing only (e.g. slow CPU runs)")
    return p
