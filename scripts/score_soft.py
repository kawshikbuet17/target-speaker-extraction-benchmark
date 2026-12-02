#!/usr/bin/env python
"""Soft-mode score: separation with NO enrollment. Reads <outputs>/<id>_s*.wav (one wav per found speaker).

    eval/.venv/bin/python scripts/score_soft.py --model-dir models/tiger            (writes results/soft.json)
    eval/.venv/bin/python scripts/score_soft.py --collect                           (README table + results/soft_summary.csv)

Metrics (no reference is given to the model; the truth is only used for scoring):
  streams              mean number of output streams; count exact = streams == true speakers
                       (synthetic: 1 target + interferers; Krisp: 2, primary + secondary)
  all-speaker SI-SDRi  synthetic: for every true speaker, the best-matching stream's SI-SDR minus the mixture's;
                       averaged over speakers (is everyone separated?)
  WER oracle pick      the stream with the lowest WER on the main speaker's transcript (best case)
  WER blind pick       the stream with the most speech (no reference, the soft-mode choice)
Whisper settings and the WER cache are the same as scripts/score.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import score as S  # noqa: E402  (re-executes under eval/.venv if needed)

import numpy as np  # noqa: E402

from tsebench_common import audio, results  # noqa: E402
from tsebench_common.paths import setup_caches  # noqa: E402
from tsebench_common.testset import TestSet  # noqa: E402

SR = 16000
README = ROOT / "README.md"
# folders scored in soft mode (separators and the demo's diarize + extract combos)
SOFT_MODELS = ["tiger", "pyannote-separation-ami", "mossformer2-ss-16k", "sepformer-whamr16k",
               "../demo/bench/combo-nemotron-realtse", "../demo/bench/combo-sortformer-realtse"]


def speech_s(x: np.ndarray, fr: int = 320) -> float:
    """Seconds of speech in a stream: 20 ms frames within 30 dB of the stream's loudest frame and above -50 dBFS."""
    n = len(x) // fr
    if n == 0:
        return 0.0
    db = 20 * np.log10(np.sqrt(np.mean(x[: n * fr].reshape(n, fr) ** 2, axis=1)) + 1e-9)
    return float(((db > db.max() - 30) & (db > -50)).sum() * fr / SR)


def true_sources(it) -> list[np.ndarray] | None:
    if it.set != "synthetic":
        return None
    srcs = [audio.load(it.path("target"), SR)[0]]
    srcs += [audio.load(it.root / p, SR)[0] for p in it.get("interferers") or []]
    return srcs


def score_model(mdir: Path, ts: TestSet, asr: S.ASR, man_sha: str) -> dict:
    outs = mdir / "outputs"
    per, cnt_exact, nstreams = {}, {"synthetic": [], "real": []}, {"synthetic": [], "real": []}
    all_sdri, tgt_sdri = [], []
    wc = {(s, k): [] for s in ("synthetic", "real") for k in ("oracle", "blind", "raw")}
    for it in ts:
        streams = sorted(outs.glob(f"{it.id}_s*.wav"))
        if not streams:
            continue
        mix, _ = audio.load(it.mix, SR)
        wavs = [S.load_out_wav(p, len(mix)) for p in streams]
        wavs = [w for w in wavs if np.abs(w).max() > 1e-4] or wavs[:1]  # silent streams are not a found speaker
        n_true = 1 + len(it.get("interferers") or []) if it.set == "synthetic" else 2
        nstreams[it.set].append(len(wavs))
        cnt_exact[it.set].append(len(wavs) == n_true)
        rec = {"streams": len(wavs), "true_speakers": n_true}
        srcs = true_sources(it)
        if srcs:
            gains = [max(S.si_sdr(w, s) for w in wavs) - S.si_sdr(mix, s) for s in srcs]
            all_sdri.append(float(np.mean(gains)))
            tgt_sdri.append(gains[0])
            rec.update(all_speaker_si_sdri=round(float(np.mean(gains)), 3), target_best_si_sdri=round(gains[0], 3))
        raw = S.wer_counts(asr.norm, it["transcript"], asr.transcribe(mix, f"{man_sha}/{it.id}/raw")["text"])
        counts = [S.wer_counts(asr.norm, it["transcript"], asr.transcribe(w, None)["text"]) for w in wavs]
        w_of = [c["errors"] / max(1, c["ref_words"]) for c in counts]
        k_or = int(np.argmin(w_of))
        k_bl = int(np.argmax([speech_s(w) for w in wavs]))
        wc[(it.set, "oracle")].append(counts[k_or])
        wc[(it.set, "blind")].append(counts[k_bl])
        wc[(it.set, "raw")].append(raw)
        rec.update(wer_oracle=round(w_of[k_or], 4), wer_blind=round(w_of[k_bl], 4), blind_is_oracle=k_bl == k_or)
        per[it.id] = rec
    q = {"whisper_reference": S.WHISPER, "n_items": len(per),
         "blind_pick": "stream with the most speech (20 ms frames within 30 dB of its peak, above -50 dBFS)"}
    for s in ("synthetic", "real"):
        if nstreams[s]:
            q[f"streams_mean_{s}"] = round(float(np.mean(nstreams[s])), 2)
            q[f"count_exact_{s}"] = round(float(np.mean(cnt_exact[s])), 4)
        for k in ("raw", "oracle", "blind"):
            q[f"wer_{s}_{k}"] = S.corpus_wer(wc[(s, k)])
    if all_sdri:
        q["all_speaker_si_sdri_db"] = round(float(np.mean(all_sdri)), 3)
        q["target_best_si_sdri_db"] = round(float(np.mean(tgt_sdri)), 3)
    q["blind_is_oracle_rate"] = round(float(np.mean([r["blind_is_oracle"] for r in per.values()])), 4) if per else None
    return {"quality": q, "per_item": per}


def pct(v):
    return "–" if v is None else f"{v * 100:.1f}%"


def db(v):
    return "–" if v is None else f"{v:.1f} dB"


def collect():
    rows = []
    for m in SOFT_MODELS:
        p = (ROOT / "models" / m / "results" / "soft.json").resolve()
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        q, name = d["quality"], d.get("name", Path(m).name)
        rows.append({"model": name, "folder": Path(m).name, **{k: q.get(k) for k in (
            "streams_mean_synthetic", "count_exact_synthetic", "streams_mean_real", "count_exact_real",
            "all_speaker_si_sdri_db", "target_best_si_sdri_db", "wer_synthetic_raw", "wer_synthetic_oracle",
            "wer_synthetic_blind", "wer_real_raw", "wer_real_oracle", "wer_real_blind", "blind_is_oracle_rate")}})
    out = ROOT / "results" / "soft_summary.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["model"])
        w.writeheader()
        w.writerows(rows)
    hdr = ("| Model | Streams syn / Krisp (true 2–3 / 2) | Count exact syn / Krisp | All-speaker SI-SDRi | "
           "WER syn oracle / blind | WER Krisp oracle / blind | Blind = oracle |\n|---|---|---|---|---|---|---|\n")
    body = "".join(
        f"| {r['model']} | {r['streams_mean_synthetic'] or '–'} / {r['streams_mean_real'] or '–'} | "
        f"{pct(r['count_exact_synthetic'])} / {pct(r['count_exact_real'])} | {db(r['all_speaker_si_sdri_db'])} | "
        f"{pct(r['wer_synthetic_oracle'])} / {pct(r['wer_synthetic_blind'])} | "
        f"{pct(r['wer_real_oracle'])} / {pct(r['wer_real_blind'])} | {pct(r['blind_is_oracle_rate'])} |\n" for r in rows)
    raw = next((r for r in rows if r["wer_real_raw"] is not None), None)
    foot = (f"\nRaw mixture WER: synthetic {pct(raw['wer_synthetic_raw'])}, Krisp {pct(raw['wer_real_raw'])}.\n" if raw else "")
    txt = README.read_text()
    a, b = "<!-- SOFT:start -->", "<!-- SOFT:end -->"
    if a in txt:
        i, j = txt.index(a) + len(a), txt.index(b)
        README.write_text(txt[:i] + "\n" + hdr + body + foot + txt[j:])
    print(hdr + body + foot)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--testset", default=str(ROOT / "data"))
    ap.add_argument("--name", default=None, help="display name (default: results.json model.name)")
    ap.add_argument("--device", choices=["cuda", "cpu"], default=None)
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    setup_caches(ROOT)
    if a.collect:
        return collect()
    import torch

    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    mdir = Path(a.model_dir).resolve()
    ts = TestSet(a.testset)
    man_sha = results.manifest_sha256(a.testset)
    asr = S.ASR(dev, ROOT / "cache" / "asr_cache.json")
    name = a.name
    rj = mdir / "results" / "results.json"
    if name is None and rj.exists():
        name = json.loads(rj.read_text())["model"].get("name")
    d = {"name": name or mdir.name, "testset_manifest_sha256": man_sha, **score_model(mdir, ts, asr, man_sha)}
    asr.save_cache()
    (mdir / "results").mkdir(parents=True, exist_ok=True)
    (mdir / "results" / "soft.json").write_text(json.dumps(d, indent=1))
    print(json.dumps(d["quality"], indent=1))


if __name__ == "__main__":
    main()
