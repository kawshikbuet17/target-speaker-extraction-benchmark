#!/usr/bin/env python
"""Benchmark WhisperX as target-speaker ASR (offline). Needs HF_TOKEN in the environment.
Writes outputs/<id>.txt (target transcript), outputs/<id>.json (all words + speakers), results/results.json + .md.
RTF includes ASR, alignment and diarization."""
import json
from pathlib import Path

from tsebench_common import audio, bench, results
from tsebench_common.device import env_info, resolve_device
from tsebench_common.paths import repo_root, setup_caches
from tsebench_common.testset import TestSet
from tsebench_common.timing import Timer

p = bench.base_parser(__doc__)
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
import wx_lib as W  # noqa: E402

threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)

mon = bench.MemoryMonitor(dev).start()
with Timer() as tl:
    m = W.WX(dev)
load_s = tl.elapsed


def process(it):
    text, words, sims, tgt = m.run(audio.load(it.mix, W.SR)[0], audio.load(it.enroll, W.SR)[0])
    (outs / f"{it.id}.txt").write_text(text + "\n")
    (outs / f"{it.id}.json").write_text(json.dumps({"target": tgt, "speaker_cosine": sims, "words": words}))


timing = bench.run(process, items, timing_items, repeats=a.repeats)
timing["load_time_s"] = round(load_s, 3)
timing["algorithmic_latency_ms"] = None
timing["algorithmic_latency_note"] = "whole file (offline ASR + clustering)"
mem = mon.stop()

diar_params = sum(p.numel() for p in m.diar.model._segmentation.model.parameters())
emb = m.diar.model._embedding
mdl = getattr(emb, "model_", None) or getattr(emb, "model", None)
diar_params += sum(p.numel() for p in mdl.parameters())
align_params = sum(p.numel() for p in m.align_model.parameters())
r = results.new_results("whisperx", "WhisperX (large-v3-turbo + community-1) target transcript", "ts-asr")
r["model"].update(variants_tested=["whisperx 3.8.6: faster-whisper large-v3-turbo fp16 (batch 16) + wav2vec2 alignment + "
                                   "pyannote speaker-diarization-community-1; target = speaker closest to the enrollment"],
                  params=diar_params, params_source="measured",
                  disk_size_mb=bench.disk_size_mb([repo_root() / "cache" / "hf" / "models--pyannote--segmentation-3.0",
                                                   repo_root() / "cache" / "hf" / "models--pyannote--wespeaker-voxceleb-resnet34-LM"]),
                  license="BSD-2-Clause (WhisperX); community-1 CC-BY-4.0 (gated); Whisper MIT", commercial="yes")
r["env"] = env_info(dev, "fp16 (ASR), fp32 (alignment, diarization)", threads,
                    ["torch", "whisperx", "faster-whisper", "ctranslate2", "pyannote.audio", "numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(timing_items)}
r["timing"] = timing
r["memory"] = mem
r["notes"] = [
    f"Params = diarization only (segmentation-3.0 + WeSpeaker, {diar_params:,}); Whisper large-v3-turbo (~809M, card) "
    f"and the wav2vec2 aligner ({align_params:,}) are not counted.",
    "Its own Whisper is the same model as the scoring reference (large-v3-turbo), but with batched decoding and "
    "WhisperX's VAD, so the raw WER is not identical to the reference.",
]
results.write_all(r, a.out)
print(json.dumps({k: timing[k] for k in ["rtf", "rtfx", "load_time_s"]}), json.dumps(mem), diar_params, align_params)
