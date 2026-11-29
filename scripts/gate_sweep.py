#!/usr/bin/env python
"""Threshold sweep for gates that save per-block scores in outputs/<id>.json ("blocks": [[s, e, score], ...]).

    eval/.venv/bin/python scripts/gate_sweep.py --model-dir models/vad-verification-gate

Prints target-frame precision / recall / F1 per set for each threshold (no WER; no model rerun).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
from tsebench_common.testset import TestSet  # noqa: E402

HOP_S = 0.01


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--outputs", default=None)
    ap.add_argument("--testset", default=str(ROOT / "data"))
    ap.add_argument("--thresholds", default="0.2,0.3,0.4,0.5,0.6,0.7")
    a = ap.parse_args()
    outs = Path(a.outputs) if a.outputs else Path(a.model_dir) / "outputs"
    ts = TestSet(a.testset)
    rows = []
    for thr in [float(t) for t in a.thresholds.split(",")]:
        res = {}
        for s in ["synthetic", "real"]:
            tp = fp = fn = 0
            for it in ts.subset(s):
                g = json.loads((outs / f"{it.id}.json").read_text())
                truth = np.load(it.path("activity"))["target"].astype(bool)
                pred = np.zeros(len(truth), bool)
                for b0, b1, sc in g["blocks"]:
                    if sc >= thr:
                        pred[int(round(b0 / HOP_S)):int(round(b1 / HOP_S))] = True
                tp += int((pred & truth).sum())
                fp += int((pred & ~truth).sum())
                fn += int((~pred & truth).sum())
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            res[s] = (p, r, 2 * p * r / (p + r) if p + r else 0.0)
        rows.append((thr, res))
    print("| Threshold | Syn P | Syn R | Syn F1 | Real P | Real R | Real F1 |")
    print("|---|---|---|---|---|---|---|")
    for thr, res in rows:
        print(f"| {thr:g} | " + " | ".join(f"{v:.3f}" for s in ["synthetic", "real"] for v in res[s]) + " |")


if __name__ == "__main__":
    main()
