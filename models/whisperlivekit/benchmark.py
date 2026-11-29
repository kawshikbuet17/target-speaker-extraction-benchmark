#!/usr/bin/env python
"""Benchmark WhisperLiveKit (faster-whisper large-v3-turbo, LocalAgreement + streaming Sortformer v2) as a
target-speaker ASR with enrollment prefeed. Each item plays in real time (enrollment, 0.3 s silence, mixture).

One real-time pass is both the quality and the timing run: with real-time playback the wall time equals the audio
time, so the speed metrics are word commit latency and the flush time after the audio ends, not RTF.
Writes outputs/<id>.txt (target transcript), outputs/<id>.json (all words with speakers) and results/.
"""
import json
from pathlib import Path

import numpy as np

from tsebench_common import audio, bench, results
from tsebench_common.device import env_info, resolve_device
from tsebench_common.paths import setup_caches
from tsebench_common.testset import TestSet
from tsebench_common.timing import Timer

p = bench.base_parser(__doc__)
p.add_argument("--speed", type=float, default=1.0, help="playback speed (1.0 = real time)")
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
import wlk_lib as W  # noqa: E402

threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)

mon = bench.MemoryMonitor(dev).start()
with Timer() as tl:
    eng = W.load()
load_s = tl.elapsed

lat_all, flush, asr_avg, asr_p95, per_item = [], [], [], [], {}
for i, it in enumerate(items):
    x, _ = audio.load(it.mix, W.SR)
    text, words, target, met, lat = W.run(x, audio.load(it.enroll, W.SR)[0], speed=a.speed)
    (outs / f"{it.id}.txt").write_text(text + "\n")
    (outs / f"{it.id}.json").write_text(json.dumps({"target": target, "words": words}))
    lat_all += lat
    flush.append(met.get("flush_after_end_s"))
    if met.get("avg_latency_ms"):
        asr_avg.append(met["avg_latency_ms"])
        asr_p95.append(met["p95_latency_ms"])
    per_item[it.id] = {"target": target, "n_words": len(words), "flush_s": met.get("flush_after_end_s"),
                       "commit_latency_median_s": round(float(np.median(lat)), 3) if lat else None}
    print(f"  {i + 1}/{len(items)} {it.id}: target {target}, {len(words)} words, flush {met.get('flush_after_end_s')} s", flush=True)
mem = mon.stop()

lat_all = np.array(lat_all)
timing = {
    "mode": "streaming", "warmup": 0, "repeats": 1, "rtf": None, "rtfx": None,
    "total_audio_s": round(sum(it.duration for it in items), 2), "load_time_s": round(load_s, 3),
    "streaming": None,
    "algorithmic_latency_ms": None,
    "algorithmic_latency_note": "LocalAgreement: a word is committed once two Whisper passes agree; see commit latency",
    "word_commit_latency_s": {"median": round(float(np.median(lat_all)), 3), "p90": round(float(np.percentile(lat_all, 90)), 3),
                              "max": round(float(lat_all.max()), 3), "n": int(len(lat_all))} if len(lat_all) else None,
    "flush_after_end_s": {"median": round(float(np.median(flush)), 3), "max": round(float(max(flush)), 3)},
    "asr_call_ms": {"mean_of_items": round(float(np.mean(asr_avg)), 1), "p95_max": round(float(max(asr_p95)), 1)} if asr_avg else None,
}

r = results.new_results("whisperlivekit", "WhisperLiveKit (faster-whisper large-v3-turbo + Sortformer v2) + enrollment prefeed", "ts-asr")
r["model"].update(variants_tested=["whisperlivekit 0.2.28, backend faster-whisper, policy localagreement, model large-v3-turbo, "
                                   "lan en, diarization sortformer (nvidia/diar_streaming_sortformer_4spk-v2, WLK's own settings)"],
                  params=None, params_source=None, license="MIT (WLK code); Whisper MIT; Sortformer v2 NVIDIA Open Model License",
                  commercial="yes")
r["env"] = env_info(dev, "auto (CTranslate2 compute_type=auto) / fp32 (Sortformer)", threads,
                    ["torch", "whisperlivekit", "faster_whisper", "ctranslate2", "nemo_toolkit"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(items)}
r["timing"] = timing
r["memory"] = mem
r["not_measured"] = {"rtf": "real-time playback (wall time = audio time); see word_commit_latency_s and flush_after_end_s",
                     "params": "framework: Whisper large-v3-turbo (809M, card) + Sortformer v2 (~117M); not counted",
                     "chunk_compute_ms": "WLK runs ASR and diarization in its own async loop; per-call ASR time is in asr_call_ms"}
r["notes"] = [
    "Enrollment prefeed: enrollment + 0.3 s silence + mixture in one session. Target = diarization label owning most token "
    "time inside the enrollment; the target transcript = that label's words after the enrollment.",
    "Word commit latency = stream-clock time when a word first appears in the output minus the word's end time in the audio.",
    "SimulStreaming (WLK's default policy, dual-licensed) was not used; LocalAgreement with faster-whisper instead.",
    "Same Whisper model as the reference ASR, but WLK's own settings (streaming buffer, its own VAD/VAC).",
]
results.write_all(r, a.out)
(Path(a.out) / "per_item_wlk.json").write_text(json.dumps(per_item, indent=1))
print(json.dumps(timing), json.dumps(mem))
