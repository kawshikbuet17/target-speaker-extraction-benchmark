#!/usr/bin/env python
"""Score one model's outputs with the shared eval env and write quality into results.json.

    python ../../scripts/score.py --model-dir .          (from a model folder)
    eval/.venv/bin/python scripts/score.py --model-dir models/silero-vad

If started with another Python, it re-runs itself with eval/.venv/bin/python.

Quality by approach (from results.json model.approach):
  extract / enhance   SI-SDR, SI-SDRi (synthetic); Whisper WER raw vs processed;
                      leaked words per minute in secondary-only segments (real set)
  separate            pick the stream closest to the enrollment (SpeechBrain ECAPA cosine),
                      then score as extract; also pick agreement with the SI-SDR oracle
  gate                frame target P/R/F1 (10 ms); WER on gated audio (mixture x mask);
                      leaked words per minute
  vad                 frame speech P/R/F1 (any speaker)
  embedding           EER and minDCF (p_target 0.01) on data/embed/trials.txt
  ts-asr              WER of <id>.txt vs target transcript

Whisper reference (fixed for every model):
  faster-whisper large-v3-turbo, float16 on GPU (int8 on CPU), beam 5, temperature 0,
  language en, condition_on_previous_text False, vad_filter False, word_timestamps True,
  Whisper EnglishTextNormalizer, corpus WER with jiwer.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_PY = ROOT / "eval" / ".venv" / "bin" / "python"

if Path(sys.prefix).resolve() != (ROOT / "eval" / ".venv").resolve() and EVAL_PY.exists() \
        and os.environ.get("TSEBENCH_NO_REEXEC") != "1":
    os.environ["TSEBENCH_NO_REEXEC"] = "1"
    # plain env for the eval interpreter (drop the caller's venv)
    os.environ.pop("VIRTUAL_ENV", None)
    os.execv(str(EVAL_PY), [str(EVAL_PY), "-I", str(Path(__file__).resolve()), *sys.argv[1:]])

sys.path.insert(0, str(ROOT / "common"))
import numpy as np  # noqa: E402

from tsebench_common import audio, results  # noqa: E402
from tsebench_common.paths import setup_caches  # noqa: E402
from tsebench_common.testset import TestSet  # noqa: E402

WHISPER = {
    "model": "large-v3-turbo", "compute_type_gpu": "float16", "compute_type_cpu": "int8",
    "beam_size": 5, "temperature": 0.0, "language": "en", "condition_on_previous_text": False,
    "vad_filter": False, "word_timestamps": True, "normalizer": "whisper EnglishTextNormalizer",
}
SR = 16000
HOP = 160


# ---------------------------------------------------------------- metrics
def si_sdr(est: np.ndarray, ref: np.ndarray) -> float:
    n = min(len(est), len(ref))
    est, ref = est[:n].astype(np.float64), ref[:n].astype(np.float64)
    est = est - est.mean()
    ref = ref - ref.mean()
    alpha = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    s = alpha * ref
    e = est - s
    return float(10 * np.log10((np.dot(s, s) + 1e-12) / (np.dot(e, e) + 1e-12)))


def prf(pred: np.ndarray, truth: np.ndarray) -> dict:
    n = min(len(pred), len(truth))
    p, t = pred[:n].astype(bool), truth[:n].astype(bool)
    tp = int((p & t).sum())
    fp = int((p & ~t).sum())
    fn = int((~p & t).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1}


def sum_prf(parts: list[dict]) -> dict:
    tp = sum(p["tp"] for p in parts)
    fp = sum(p["fp"] for p in parts)
    fn = sum(p["fn"] for p in parts)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def segments_to_frames(segs, n_frames: int, hop_s: float = HOP / SR) -> np.ndarray:
    m = np.zeros(n_frames, bool)
    for s, e in segs:
        a, b = int(round(s / hop_s)), int(round(e / hop_s))
        m[max(0, a): max(0, min(n_frames, b))] = True
    return m


def eer_mindcf(scores: np.ndarray, labels: np.ndarray, p_target=0.01, c_miss=1.0, c_fa=1.0) -> tuple[float, float]:
    order = np.argsort(scores)
    labels = labels[order]
    n_t = labels.sum()
    n_n = len(labels) - n_t
    # threshold below each score: miss = targets at or below, fa = non-targets above
    miss = np.r_[0, np.cumsum(labels)] / n_t
    fa = 1 - np.r_[0, np.cumsum(1 - labels)] / n_n
    i = np.argmin(np.abs(miss - fa))
    eer = float((miss[i] + fa[i]) / 2)
    dcf = c_miss * p_target * miss + c_fa * (1 - p_target) * fa
    dcf_norm = dcf / min(c_miss * p_target, c_fa * (1 - p_target))
    return eer, float(dcf_norm.min())


# ---------------------------------------------------------------- ASR
class ASR:
    def __init__(self, device: str, cache_path: Path):
        self.device = device
        self.model = None
        self.cache_path = cache_path
        self.cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        from whisper_normalizer.english import EnglishTextNormalizer

        self.norm = EnglishTextNormalizer()

    def _load(self):
        if self.model is None:
            import torch  # noqa: F401  (loads cuDNN/cuBLAS libs for ctranslate2)
            from faster_whisper import WhisperModel

            ct = WHISPER["compute_type_gpu"] if self.device == "cuda" else WHISPER["compute_type_cpu"]
            self.model = WhisperModel(WHISPER["model"], device=self.device, compute_type=ct)

    def transcribe(self, x: np.ndarray, key: str | None = None) -> dict:
        """Returns {"text": str, "words": [[start, end, word], ...]}."""
        if key and key in self.cache:
            return self.cache[key]
        self._load()
        if len(x) < SR // 10 or np.abs(x).max() < 1e-5:
            out = {"text": "", "words": []}
        else:
            segs, _ = self.model.transcribe(
                x.astype(np.float32), language=WHISPER["language"], beam_size=WHISPER["beam_size"],
                temperature=WHISPER["temperature"], condition_on_previous_text=WHISPER["condition_on_previous_text"],
                vad_filter=WHISPER["vad_filter"], word_timestamps=WHISPER["word_timestamps"])
            words, texts = [], []
            for s in segs:
                texts.append(s.text)
                for w in s.words or []:
                    words.append([round(w.start, 3), round(w.end, 3), w.word])
            out = {"text": " ".join(t.strip() for t in texts).strip(), "words": words}
        if key:
            self.cache[key] = out
        return out

    def save_cache(self):
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache))


def wer_counts(norm, ref: str, hyp: str) -> dict:
    import jiwer

    r, h = norm(ref).strip(), norm(hyp).strip()
    if not r:
        return {"ref_words": 0, "errors": len(h.split()) if h else 0, "sub": 0, "del": 0,
                "ins": len(h.split()) if h else 0}
    o = jiwer.process_words(r, h if h else "")
    return {"ref_words": len(r.split()), "errors": o.substitutions + o.deletions + o.insertions,
            "sub": o.substitutions, "del": o.deletions, "ins": o.insertions}


def corpus_wer(counts: list[dict]) -> float | None:
    n = sum(c["ref_words"] for c in counts)
    return round(sum(c["errors"] for c in counts) / n, 4) if n else None


def leaked_words(asr_out: dict, item) -> tuple[int, float]:
    """Words whose midpoint falls in secondary-only segments; returns (count, minutes)."""
    segs = [s for s in item.get("segments", []) if s["label"] == "secondary"]
    mins = sum(s["end"] - s["start"] for s in segs) / 60.0
    cnt = 0
    for st, en, _w in asr_out["words"]:
        mid = (st + en) / 2
        if any(s["start"] <= mid < s["end"] for s in segs):
            cnt += 1
    return cnt, mins


# ---------------------------------------------------------------- per-approach scoring
def load_out_wav(path: Path, n: int) -> np.ndarray:
    x, _ = audio.load(path, SR)
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    return x[:n]


def score_audio_outputs(items, get_wav, asr: ASR, quality: dict, man_sha: str, tag: str):
    """Shared by extract / enhance / separate / gate: SI-SDR(i), WER raw vs processed, leakage."""
    per = {}
    sisdr, sisdri = [], []
    by_sir = {}
    wc_raw = {"synthetic": [], "real": []}
    wc_proc = {"synthetic": [], "real": []}
    wc_clean = []
    leak_raw = [0, 0.0]
    leak_proc = [0, 0.0]
    for it in items:
        mix, _ = audio.load(it.mix, SR)
        est = get_wav(it, len(mix))
        if est is None:
            continue
        rec = {}
        if it.set == "synthetic":
            tgt, _ = audio.load(it.path("target"), SR)
            s_mix = si_sdr(mix, tgt)
            s_est = si_sdr(est, tgt)
            rec.update(si_sdr=round(s_est, 3), si_sdr_mix=round(s_mix, 3), si_sdri=round(s_est - s_mix, 3))
            sisdr.append(s_est)
            sisdri.append(s_est - s_mix)
            by_sir.setdefault(str(it["sir_db"]), []).append(s_est - s_mix)
            clean = asr.transcribe(tgt, f"{man_sha}/{it.id}/clean")
            wc_clean.append(wer_counts(asr.norm, it["transcript"], clean["text"]))
        raw = asr.transcribe(mix, f"{man_sha}/{it.id}/raw")
        proc = asr.transcribe(est, None)
        c_raw = wer_counts(asr.norm, it["transcript"], raw["text"])
        c_proc = wer_counts(asr.norm, it["transcript"], proc["text"])
        wc_raw[it.set].append(c_raw)
        wc_proc[it.set].append(c_proc)
        rec.update(wer_raw=round(c_raw["errors"] / max(1, c_raw["ref_words"]), 4),
                   wer_proc=round(c_proc["errors"] / max(1, c_proc["ref_words"]), 4),
                   hyp=proc["text"])
        if it.set == "real":
            a, m = leaked_words(raw, it)
            b, _ = leaked_words(proc, it)
            leak_raw[0] += a
            leak_raw[1] += m
            leak_proc[0] += b
            leak_proc[1] += m
            rec.update(leaked_raw=a, leaked_proc=b, secondary_min=round(m, 3))
        per[it.id] = rec
    q = {}
    if sisdr:
        q["si_sdr_db"] = round(float(np.mean(sisdr)), 3)
        q["si_sdri_db"] = round(float(np.mean(sisdri)), 3)
        q["si_sdri_db_by_sir"] = {k: round(float(np.mean(v)), 3) for k, v in sorted(by_sir.items(), key=lambda kv: int(kv[0]))}
    q["wer_synthetic_clean_target"] = corpus_wer(wc_clean)
    for s in ["synthetic", "real"]:
        q[f"wer_{s}_raw"] = corpus_wer(wc_raw[s])
        q[f"wer_{s}_{tag}"] = corpus_wer(wc_proc[s])
    for s in ["synthetic", "real"]:
        pr = [per[k]["wer_proc"] for k in per if (k.startswith("syn") if s == "synthetic" else not k.startswith("syn"))]
        rr = [per[k]["wer_raw"] for k in per if (k.startswith("syn") if s == "synthetic" else not k.startswith("syn"))]
        if pr:
            q[f"wer_{s}_raw_median_item"] = round(float(np.median(rr)), 4)
            q[f"wer_{s}_{tag}_median_item"] = round(float(np.median(pr)), 4)
    if leak_raw[1] > 0:
        q["leaked_words_per_min_raw"] = round(leak_raw[0] / leak_raw[1], 3)
        q[f"leaked_words_per_min_{tag}"] = round(leak_proc[0] / leak_proc[1], 3)
    quality.update(q)
    return per


class Picker:
    """Fixed embedding for separate+pick: SpeechBrain ECAPA (spkrec-ecapa-voxceleb)."""

    def __init__(self, device):
        from speechbrain.inference.speaker import EncoderClassifier

        self.m = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(ROOT / "cache" / "speechbrain" / "spkrec-ecapa-voxceleb"),
            run_opts={"device": "cuda:0" if device == "cuda" else device})

    def emb(self, x: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            e = self.m.encode_batch(torch.from_numpy(x[None].astype(np.float32)))
        e = e.squeeze().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default=".")
    ap.add_argument("--testset", default=str(ROOT / "data"))
    ap.add_argument("--outputs", default=None, help="default: <model-dir>/outputs")
    ap.add_argument("--results", default=None, help="results dir of a variant (default: <model-dir>/results)")
    ap.add_argument("--device", choices=["cuda", "cpu"], default=None)
    args = ap.parse_args()
    setup_caches(ROOT)

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    mdir = Path(args.model_dir).resolve()
    outs = Path(args.outputs).resolve() if args.outputs else mdir / "outputs"
    rdir = Path(args.results).resolve() if args.results else mdir / "results"
    rpath = rdir / "results.json"
    r = results.load(rpath)
    approach = r["model"]["approach"]
    ts = TestSet(args.testset)
    man_sha = results.manifest_sha256(args.testset)
    asr = ASR(device, ROOT / "cache" / "asr_cache.json")
    quality = {"whisper_reference": dict(WHISPER, device=device)}
    per = {}
    items = list(ts)

    if approach in ("extract", "enhance"):
        def get(it, n):
            p = outs / f"{it.id}.wav"
            return load_out_wav(p, n) if p.exists() else None
        per = score_audio_outputs(items, get, asr, quality, man_sha, "processed")

    elif approach == "separate":
        picker = Picker(device)
        agree = []

        def get(it, n):
            streams = sorted(outs.glob(f"{it.id}_s*.wav"))
            if not streams:
                return None
            enr, _ = audio.load(it.enroll, SR)
            e = picker.emb(enr)
            wavs = [load_out_wav(p, n) for p in streams]
            sims = [float(np.dot(e, picker.emb(w))) for w in wavs]
            k = int(np.argmax(sims))
            if it.set == "synthetic":
                tgt, _ = audio.load(it.path("target"), SR)
                agree.append(k == int(np.argmax([si_sdr(w, tgt) for w in wavs])))
            return wavs[k]
        per = score_audio_outputs(items, get, asr, quality, man_sha, "processed")
        quality["pick_agrees_with_oracle"] = round(float(np.mean(agree)), 4) if agree else None
        quality["pick_embedding"] = "speechbrain/spkrec-ecapa-voxceleb (cosine)"

    elif approach == "gate":
        parts = {"synthetic": [], "real": []}
        drift = []

        def get(it, n):
            p = outs / f"{it.id}.json"
            if not p.exists():
                return None
            g = json.loads(p.read_text())
            act = np.load(it.path("activity"))
            nf = len(act["target"])
            pred = segments_to_frames(g["segments"], nf)
            parts[it.set].append(prf(pred, act["target"]))
            if g.get("channel0_drift") is not None:
                drift.append(g["channel0_drift"])
            mix, _ = audio.load(it.mix, SR)
            mask = np.repeat(pred.astype(np.float32), HOP)
            mask = np.pad(mask, (0, max(0, n - len(mask))))[:n]
            k = np.hanning(81)[:, None].ravel()
            mask = np.convolve(mask, k / k.sum(), mode="same")  # 5 ms fades
            return mix[:n] * mask
        per = score_audio_outputs(items, get, asr, quality, man_sha, "gated")
        for s in parts:
            if parts[s]:
                quality[f"target_frames_{s}"] = sum_prf(parts[s])
        if drift:
            quality["channel0_drift_rate"] = round(float(np.mean(drift)), 4)

    elif approach == "vad":
        parts = {"synthetic": [], "real": []}
        for it in items:
            p = outs / f"{it.id}.json"
            if not p.exists():
                continue
            g = json.loads(p.read_text())
            act = np.load(it.path("activity"))
            pred = segments_to_frames(g["segments"], len(act["speech"]))
            pr = prf(pred, act["speech"])
            parts[it.set].append(pr)
            per[it.id] = {k: round(v, 4) if isinstance(v, float) else v for k, v in pr.items()}
        for s in parts:
            if parts[s]:
                quality[f"speech_frames_{s}"] = sum_prf(parts[s])

    elif approach == "embedding":
        npz = np.load(outs / "embeddings.npz")
        emb = {k: npz[k].ravel() / (np.linalg.norm(npz[k]) + 1e-9) for k in npz.files}

        def score_trials(path):
            lab, sc = [], []
            for line in path.read_text().split("\n"):
                if not line.strip():
                    continue
                l, a, b = line.split()
                if a not in emb or b not in emb:
                    return None
                lab.append(int(l))
                sc.append(float(np.dot(emb[a], emb[b])))
            eer, dcf = eer_mindcf(np.array(sc), np.array(lab))
            return {"eer": round(eer, 5), "min_dcf_p001": round(dcf, 4), "n_trials": len(lab),
                    "n_target_trials": int(sum(lab))}

        clean = score_trials(ts.root / ts.meta["trials"])
        quality.update(clean)
        quality["trial_set"] = "data/embed/trials.txt (LibriSpeech test-clean, clean vs clean)"
        hard_p = ts.root / "embed_hard" / "trials.txt"
        if hard_p.exists():
            hard = score_trials(hard_p)
            if hard is None:
                quality["hard"] = "not measured: embeddings for data/embed_hard missing"
            else:
                hard["trial_set"] = "data/embed_hard/trials.txt (clean enrollment vs noisy mixture crops)"
                quality["hard"] = hard

    elif approach == "ts-asr":
        wc = {"synthetic": [], "real": []}
        for it in items:
            p = outs / f"{it.id}.txt"
            if not p.exists():
                continue
            hyp = p.read_text().strip()
            c = wer_counts(asr.norm, it["transcript"], hyp)
            wc[it.set].append(c)
            mix, _ = audio.load(it.mix, SR)
            raw = asr.transcribe(mix, f"{man_sha}/{it.id}/raw")
            c_raw = wer_counts(asr.norm, it["transcript"], raw["text"])
            per[it.id] = {"wer": round(c["errors"] / max(1, c["ref_words"]), 4),
                          "wer_whisper_raw": round(c_raw["errors"] / max(1, c_raw["ref_words"]), 4), "hyp": hyp}
            wc.setdefault(it.set + "_raw", []).append(c_raw)
        for s in ["synthetic", "real"]:
            quality[f"wer_{s}_tsasr"] = corpus_wer(wc[s])
            quality[f"wer_{s}_raw"] = corpus_wer(wc.get(s + "_raw", []))
        # leakage: target-assigned words (with timestamps in outputs/<id>.json) inside secondary-only segments
        lk_raw, lk_ts, mins = 0, 0, 0.0
        for it in items:
            jp = outs / f"{it.id}.json"
            if it.set != "real" or not jp.exists():
                continue
            g = json.loads(jp.read_text())
            if "words" not in g:
                continue
            words = [[w[2], w[3], w[0]] for w in g["words"] if w[1] == g.get("target") and w[2] is not None]
            n, m_ = leaked_words({"words": words}, it)
            mix, _ = audio.load(it.mix, SR)
            r_, _ = leaked_words(asr.transcribe(mix, f"{man_sha}/{it.id}/raw"), it)
            lk_ts, lk_raw, mins = lk_ts + n, lk_raw + r_, mins + m_
        if mins > 0:
            quality["leaked_words_per_min_raw"] = round(lk_raw / mins, 3)
            quality["leaked_words_per_min_tsasr"] = round(lk_ts / mins, 3)
    else:
        raise SystemExit(f"unknown approach {approach}")

    asr.save_cache()
    if approach in ("vad", "embedding"):
        quality.pop("whisper_reference", None)
    r["quality"] = quality
    results.write_all(r, rdir)
    (rdir / "per_item.json").write_text(json.dumps(per, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in quality.items() if k != "whisper_reference"}, indent=1))


if __name__ == "__main__":
    main()
