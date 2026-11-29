#!/usr/bin/env python
"""Build the shared test set in data/ (fixed seed, reproducible).

Run with the eval env:
    eval/.venv/bin/python scripts/build_testset.py --out data

Parts
  synthetic/  24 mixtures from LibriSpeech test-clean:
              SIR {0, 5, 10} dB x {1, 2} interferers x 4, length 10-30 s,
              pink noise at 20-30 dB SNR, 3-5 s enrollment (other utterance of target),
              clean target, transcript, 10 ms activity frames (energy detector on clean sources).
  real/       10 files from the Krisp Voice Isolation Benchmark (CC-BY-NC-4.0, eval only):
              4 work + 4 call_center + 2 phone_calls. Enrollment = first 3-5 s of the first
              primary-only segment; the scored audio starts after that segment. If less
              than 15 s would remain (phone calls: one long segment), the whole file is
              scored and the enrollment clip lies inside it (flag enroll_inside_scored_audio).
  embed/      160 clean utterance crops (40 speakers x 4) + trials.txt for EER / minDCF.
  embed_hard/ clean enrollments vs crops of the noisy mixtures (target-over-interferer and
              interferer-only); own trials.txt. Not listed in manifest.json.

All audio is stored as 16 kHz mono 16-bit WAV. data/manifest.json lists everything,
with a sha256 per file so two builds can be compared.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
from tsebench_common import audio  # noqa: E402

SR = 16000
HOP = 160  # 10 ms frames
LIBRI_URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"
KRISP_REPO = "Krisp-AI/VoiceIsolation-Benchmark-Dataset"
KRISP_PICK = {"work": 4, "call_center": 4, "phone_calls": 2}
SIRS = [0, 5, 10]
N_INTERF = [1, 2]
PER_CELL = 4


# ---------------------------------------------------------------- helpers
def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def download(url: str, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dst)


def frame_activity(x: np.ndarray, rel_db: float = 40.0, abs_db: float = -55.0,
                   min_gap: int = 20, min_len: int = 5) -> np.ndarray:
    """Energy-based 10 ms activity on a clean source (no model, so no bias toward any VAD)."""
    n = len(x) // HOP
    if n == 0:
        return np.zeros(0, bool)
    fr = x[: n * HOP].reshape(n, HOP)
    db = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12)
    act = (db > db.max() - rel_db) & (db > abs_db)
    act = _fill_gaps(act, min_gap)
    return _drop_short(act, min_len)


def _runs(a: np.ndarray):
    """Yield (start, end, value) runs."""
    if len(a) == 0:
        return
    idx = np.flatnonzero(np.diff(a.astype(np.int8))) + 1
    starts = np.r_[0, idx]
    ends = np.r_[idx, len(a)]
    for s, e in zip(starts, ends):
        yield s, e, bool(a[s])


def _fill_gaps(a, n):
    a = a.copy()
    runs = list(_runs(a))
    for i, (s, e, v) in enumerate(runs):
        if not v and 0 < i < len(runs) - 1 and e - s < n:
            a[s:e] = True
    return a


def _drop_short(a, n):
    a = a.copy()
    for s, e, v in _runs(a):
        if v and e - s < n:
            a[s:e] = False
    return a


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    f = np.fft.rfft(white)
    k = np.arange(len(f))
    k[0] = 1
    f = f / np.sqrt(k)
    y = np.fft.irfft(f, n)
    return (y / (np.std(y) + 1e-12)).astype(np.float32)


def power(x: np.ndarray, act: np.ndarray | None = None) -> float:
    if act is not None and act.any():
        m = np.repeat(act, HOP)[: len(x)]
        x = x[: len(m)][m]
    return float(np.mean(x ** 2) + 1e-12)


def trim_silence(x: np.ndarray) -> np.ndarray:
    act = frame_activity(x)
    if not act.any():
        return x
    idx = np.flatnonzero(act)
    return x[idx[0] * HOP: (idx[-1] + 1) * HOP]


# ---------------------------------------------------------------- LibriSpeech
def load_librispeech(raw: Path) -> dict:
    tgz = raw / "test-clean.tar.gz"
    base = raw / "LibriSpeech" / "test-clean"
    if not base.exists():
        download(LIBRI_URL, tgz)
        print("extracting LibriSpeech test-clean")
        with tarfile.open(tgz) as tf:
            try:
                tf.extractall(raw, filter="data")
            except TypeError:  # python < 3.10.12
                tf.extractall(raw)
    utts = {}  # spk -> list of (utt_id, path, text)
    for trans in sorted(base.glob("*/*/*.trans.txt")):
        spk = trans.parent.parent.name
        for line in trans.read_text().splitlines():
            uid, text = line.split(" ", 1)
            utts.setdefault(spk, []).append((uid, trans.parent / f"{uid}.flac", text))
    for spk in utts:
        utts[spk].sort()
    return dict(sorted(utts.items()))


def utt_dur(path: Path) -> float:
    return audio.duration(path)


def build_synthetic(utts: dict, out: Path, rng: np.random.Generator) -> list[dict]:
    spks = list(utts)
    items = []
    durs = {}

    def dur(p):
        if p not in durs:
            durs[p] = utt_dur(p)
        return durs[p]

    k = 0
    for sir in SIRS:
        for n_int in N_INTERF:
            for rep in range(PER_CELL):
                iid = f"syn_{k:03d}"
                k += 1
                tgt_spk = spks[rng.integers(len(spks))]
                cands = [u for u in utts[tgt_spk] if 8.0 <= dur(u[1]) <= 22.0]
                if len(cands) < 2:
                    cands = sorted(utts[tgt_spk], key=lambda u: -dur(u[1]))[:5]
                ti = rng.integers(len(cands))
                t_uid, t_path, t_text = cands[ti]
                # enrollment: a different utterance of the same speaker
                others = [u for u in utts[tgt_spk] if u[0] != t_uid and dur(u[1]) >= 4.0]
                e_uid, e_path, _ = others[rng.integers(len(others))]

                tgt, _ = audio.load(t_path, SR)
                extra = rng.uniform(2.0, 6.0)
                total = min(30.0, max(10.0, len(tgt) / SR + extra))
                n = int(total * SR)
                if len(tgt) > n:
                    tgt = tgt[:n]
                off = int(rng.uniform(0, (n - len(tgt)) / SR) * SR) if n > len(tgt) else 0
                target = np.zeros(n, np.float32)
                target[off: off + len(tgt)] = tgt

                # interferers: other speakers, concatenated utterances filling the mixture with gaps
                int_spks = [s for s in spks if s != tgt_spk]
                chosen = [int_spks[i] for i in rng.choice(len(int_spks), size=n_int, replace=False)]
                interf = []
                for s in chosen:
                    sig = np.zeros(n, np.float32)
                    pos = int(rng.uniform(0, 1.5) * SR)
                    order = rng.permutation(len(utts[s]))
                    j = 0
                    while pos < n and j < len(order):
                        u, _ = audio.load(utts[s][order[j]][1], SR)
                        u = trim_silence(u)
                        seg = u[: n - pos]
                        sig[pos: pos + len(seg)] += seg
                        pos += len(seg) + int(rng.uniform(0.3, 1.5) * SR)
                        j += 1
                    interf.append(sig)

                t_act = frame_activity(target)
                i_acts = [frame_activity(s) for s in interf]
                # SIR over active frames: target power vs total interferer power (split equally)
                pt = power(target, t_act)
                for idx, s in enumerate(interf):
                    pi = power(s, i_acts[idx])
                    want = pt / (10 ** (sir / 10)) / n_int
                    interf[idx] = (s * np.sqrt(want / pi)).astype(np.float32)
                snr = rng.uniform(20, 30)
                noise = pink_noise(n, rng) * np.sqrt(pt / (10 ** (snr / 10)))
                mix = target + sum(interf) + noise
                g = 0.9 / max(1e-6, np.abs(mix).max())
                mix, target = mix * g, target * g
                interf = [s * g for s in interf]

                enr, _ = audio.load(e_path, SR)
                enr = trim_silence(enr)
                el = rng.uniform(3.0, 5.0)
                enr = enr[: int(el * SR)]
                enr = enr * (0.5 / max(1e-6, np.abs(enr).max()))

                d = out / "synthetic" / iid
                audio.save(d / "mix.wav", mix, SR)
                audio.save(d / "target.wav", target, SR)
                audio.save(d / "enroll.wav", enr, SR)
                ipaths = []
                for idx, s in enumerate(interf):
                    audio.save(d / f"interf{idx}.wav", s, SR)
                    ipaths.append(f"synthetic/{iid}/interf{idx}.wav")
                nf = n // HOP
                t_act = frame_activity(target)[:nf]
                i_union = np.zeros(nf, bool)
                for a in i_acts:
                    i_union[: len(a[:nf])] |= a[:nf]
                np.savez_compressed(d / "activity.npz", target=t_act, interferers=i_union,
                                    speech=t_act | i_union, hop_s=HOP / SR)
                items.append({
                    "id": iid, "set": "synthetic", "sr": SR, "duration": round(n / SR, 3),
                    "mix": f"synthetic/{iid}/mix.wav", "target": f"synthetic/{iid}/target.wav",
                    "enroll": f"synthetic/{iid}/enroll.wav", "interferers": ipaths,
                    "activity": f"synthetic/{iid}/activity.npz",
                    "transcript": t_text.lower(), "speaker": tgt_spk, "target_utt": t_uid,
                    "enroll_utt": e_uid, "interferer_speakers": chosen,
                    "sir_db": sir, "snr_db": round(float(snr), 2), "n_interferers": n_int,
                    "target_offset_s": round(off / SR, 3), "timing": rep == 0,
                })
                print(f"  {iid}: spk {tgt_spk} sir {sir} n_int {n_int} dur {n / SR:.1f}s")
    return items


# ---------------------------------------------------------------- Krisp
def build_real(out: Path, raw: Path, rng: np.random.Generator) -> list[dict]:
    from huggingface_hub import hf_hub_download

    items = []
    for scen, k in KRISP_PICK.items():
        meta_p = Path(hf_hub_download(KRISP_REPO, f"{scen}/metadata.jsonl", repo_type="dataset",
                                      cache_dir=str(raw / "krisp"), token=False))
        rows = [json.loads(l) for l in meta_p.read_text().splitlines() if l.strip()]
        rows.sort(key=lambda r: r["id"])
        elig = []
        for r in rows:
            segs = sorted(r["segments"], key=lambda s: s["start"])
            first_p = next((s for s in segs if s["label"] == "primary" and s["end"] - s["start"] >= 3.0), None)
            if first_p is None:
                continue
            after = [s for s in segs if s["start"] >= first_p["end"] - 1e-6]
            if scen != "phone_calls" and not any(s["label"] == "secondary" for s in after):
                continue
            if not any(s["label"] in ("primary", "mix") and s.get("text") for s in after):
                continue
            elig.append((r, segs, first_p))
        pick = sorted(rng.choice(len(elig), size=k, replace=False).tolist())
        for pi, j in enumerate(pick):
            r, segs, first_p = elig[j]
            iid = f"krisp_{scen}_{r['id']}"
            wav = Path(hf_hub_download(KRISP_REPO, f"{scen}/{r['file_name']}", repo_type="dataset",
                                       cache_dir=str(raw / "krisp"), token=False))
            x, _ = audio.load(wav, SR)
            e0 = first_p["start"]
            e1 = min(first_p["end"], e0 + 5.0)
            enr = x[int(e0 * SR): int(e1 * SR)]
            cut = first_p["end"]
            enroll_inside = False
            if len(x) / SR - cut < 15.0:
                # e.g. phone calls: one long primary segment. Its text cannot be split, so keep
                # the whole file; the enrollment clip is then part of the scored audio.
                cut = 0.0
                enroll_inside = True
            y = x[int(cut * SR):]
            rel = []
            for s in segs:
                if s["start"] < cut - 1e-6:
                    continue
                rel.append({"start": round(s["start"] - cut, 3), "end": round(s["end"] - cut, 3),
                            "label": s["label"], "text": s.get("text")})
            ref = " ".join(s["text"] for s in rel if s["label"] in ("primary", "mix") and s.get("text"))
            d = out / "real" / iid
            audio.save(d / "mix.wav", y, SR)
            audio.save(d / "enroll.wav", enr, SR)
            nf = len(y) // HOP
            tgt = np.zeros(nf, bool)
            sec = np.zeros(nf, bool)
            for s in rel:
                a, b = int(s["start"] * SR / HOP), int(s["end"] * SR / HOP)
                if s["label"] in ("primary", "mix"):
                    tgt[a:b] = True
                if s["label"] in ("secondary", "mix"):
                    sec[a:b] = True
            np.savez_compressed(d / "activity.npz", target=tgt, interferers=sec, speech=tgt | sec,
                                hop_s=HOP / SR)
            items.append({
                "id": iid, "set": "real", "scenario": scen, "sr": SR, "duration": round(len(y) / SR, 3),
                "mix": f"real/{iid}/mix.wav", "enroll": f"real/{iid}/enroll.wav",
                "activity": f"real/{iid}/activity.npz", "transcript": ref, "segments": rel,
                "source_file": f"{scen}/{r['file_name']}", "score_start_s": round(cut, 3),
                "enroll_span_s": [round(e0, 3), round(e1, 3)], "speaker": r["speaker_id"],
                "enroll_inside_scored_audio": enroll_inside,
                "timing": pi == 0 and scen in ("work", "call_center"),
            })
            print(f"  {iid}: dur {len(y) / SR:.1f}s enroll {e1 - e0:.1f}s")
    return items


# ---------------------------------------------------------------- embedding trials
def build_embed(utts: dict, out: Path, rng: np.random.Generator) -> str:
    lines = []
    ids = []
    for spk in utts:
        cands = [u for u in utts[spk] if utt_dur(u[1]) >= 4.0]
        pick = rng.choice(len(cands), size=min(4, len(cands)), replace=False)
        for j in sorted(pick.tolist()):
            uid, p, _ = cands[j]
            x, _ = audio.load(p, SR)
            x = trim_silence(x)
            L = int(rng.uniform(3.0, 8.0) * SR)
            x = x[:L]
            eid = f"emb_{uid}"
            audio.save(out / "embed" / f"{eid}.wav", x, SR)
            ids.append((eid, spk))
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            lines.append(f"{int(ids[i][1] == ids[j][1])} {ids[i][0]} {ids[j][0]}")
    (out / "embed" / "trials.txt").write_text("\n".join(lines) + "\n")
    (out / "embed" / "utts.txt").write_text("\n".join(f"{e} {s}" for e, s in ids) + "\n")
    print(f"  embed: {len(ids)} utts, {len(lines)} trials ({sum(l[0] == '1' for l in lines)} target)")
    return "embed/trials.txt"


def build_embed_hard(out: Path) -> None:
    """Hard trials from the synthetic set (no randomness; uses files already built).

    Enrollment side: each mixture's clean enroll.wav (label = target speaker).
    Test side, cut from the noisy mixtures:
      mixT_<id>  4 s where the target talks over the interferers (label = target speaker)
      mixI_<id>  up to 4 s where only the interferer talks (1-interferer mixtures; label = interferer)
    This is what a VAD + verification gate sees. Written to embed_hard/ with its own
    trials.txt and utts.txt; manifest.json is not changed.
    """
    man = json.loads((out / "manifest.json").read_text())
    d = out / "embed_hard"
    d.mkdir(parents=True, exist_ok=True)
    enr, tests = [], []
    for it in man["items"]:
        if it["set"] != "synthetic":
            continue
        mix, _ = audio.load(out / it["mix"], SR)
        act = np.load(out / it["activity"])
        t_act, i_act = act["target"], act["interferers"]
        e, _ = audio.load(out / it["enroll"], SR)
        audio.save(d / f"enr_{it['id']}.wav", e, SR)
        enr.append((f"enr_{it['id']}", it["speaker"]))
        # target crop: first 4 s window starting at a target-active frame with >= 70 % target activity
        W = 400
        for s in np.flatnonzero(t_act):
            if s + W <= len(t_act) and t_act[s:s + W].mean() >= 0.7:
                audio.save(d / f"mixT_{it['id']}.wav", mix[s * HOP:(s + W) * HOP], SR)
                tests.append((f"mixT_{it['id']}", it["speaker"]))
                break
        if it["n_interferers"] == 1:
            only = i_act[: len(t_act)] & ~t_act[: len(i_act)]
            best = max(_runs(only), key=lambda r: (r[2], r[1] - r[0]), default=None)
            if best and best[2] and best[1] - best[0] >= 150:
                a, b = best[0], min(best[1], best[0] + W)
                audio.save(d / f"mixI_{it['id']}.wav", mix[a * HOP:b * HOP], SR)
                tests.append((f"mixI_{it['id']}", it["interferer_speakers"][0]))
    lines = [f"{int(se == st)} {e} {t}" for e, se in enr for t, st in tests]
    (d / "trials.txt").write_text("\n".join(lines) + "\n")
    (d / "utts.txt").write_text("\n".join(f"{u} {s}" for u, s in enr + tests) + "\n")
    n_t = sum(l[0] == "1" for l in lines)
    print(f"  embed_hard: {len(enr)} enroll, {len(tests)} mixture crops, {len(lines)} trials ({n_t} target)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "data"))
    ap.add_argument("--raw", default=None, help="download cache (default: <out>/raw)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-real", action="store_true")
    ap.add_argument("--embed-hard-only", action="store_true",
                    help="only (re)build data/embed_hard from an existing build")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    raw = Path(args.raw).resolve() if args.raw else out / "raw"
    out.mkdir(parents=True, exist_ok=True)
    if args.embed_hard_only:
        build_embed_hard(out)
        return

    utts = load_librispeech(raw)
    print(f"LibriSpeech test-clean: {len(utts)} speakers")
    print("building synthetic set")
    items = build_synthetic(utts, out, np.random.default_rng(args.seed))
    if not args.skip_real:
        print("building real set (Krisp)")
        items += build_real(out, raw, np.random.default_rng(args.seed + 1))
    print("building embedding trials")
    trials = build_embed(utts, out, np.random.default_rng(args.seed + 2))

    files = {}
    for sub in ["synthetic", "real", "embed"]:
        for p in sorted((out / sub).rglob("*")) if (out / sub).exists() else []:
            if p.is_file():
                files[str(p.relative_to(out))] = sha(p)
    manifest = {
        "version": 1, "seed": args.seed, "name": "tsebench-v1",
        "description": "24 LibriSpeech test-clean mixtures + 10 Krisp VI files (16 kHz)",
        "sr": SR, "frame_hop_s": HOP / SR,
        "items": items, "trials": trials, "embed_utts": "embed/utts.txt",
        "files_sha256": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    tot = sum(i["duration"] for i in items)
    print(f"done: {len(items)} items, {tot / 60:.1f} min audio, manifest sha "
          f"{hashlib.sha256((out / 'manifest.json').read_bytes()).hexdigest()[:16]}")
    print("building hard embedding trials")
    build_embed_hard(out)


if __name__ == "__main__":
    main()
