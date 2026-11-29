"""Access to the shared test set built by scripts/build_testset.py.

data/manifest.json:
{
  "version": 1, "seed": 0,
  "items": [
    {"id": "syn_000", "set": "synthetic", "mix": "synthetic/syn_000/mix.wav",
     "enroll": "synthetic/syn_000/enroll.wav", "target": "synthetic/syn_000/target.wav",
     "interferers": ["synthetic/syn_000/interf0.wav"], "sr": 16000, "duration": 18.2,
     "transcript": "...", "activity": "synthetic/syn_000/activity.npz",
     "sir_db": 5, "n_interferers": 1, "timing": true, "speaker": "1089"},
    {"id": "krisp_work_001", "set": "real", "mix": "real/krisp_work_001/mix.wav",
     "enroll": "real/krisp_work_001/enroll.wav", "score_start": 6.1, "transcript": "...",
     "segments": [{"start":0.0,"end":5.0,"label":"primary","text":"..."}], ...}
  ],
  "trials": "trials.txt"
}
Paths are relative to the data dir.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Item:
    raw: dict
    root: Path

    def __getitem__(self, k):
        return self.raw[k]

    def get(self, k, default=None):
        return self.raw.get(k, default)

    @property
    def id(self) -> str:
        return self.raw["id"]

    @property
    def set(self) -> str:
        return self.raw["set"]

    def path(self, key: str) -> Path | None:
        v = self.raw.get(key)
        return None if v is None else self.root / v

    @property
    def mix(self) -> Path:
        return self.root / self.raw["mix"]

    @property
    def enroll(self) -> Path:
        return self.root / self.raw["enroll"]

    @property
    def duration(self) -> float:
        return float(self.raw["duration"])


class TestSet:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        mf = self.root / "manifest.json"
        if not mf.exists():
            raise FileNotFoundError(f"{mf} not found. Run scripts/build_testset.py first.")
        self.meta = json.loads(mf.read_text())
        self.items = [Item(it, self.root) for it in self.meta["items"]]

    def __iter__(self):
        return iter(self.items)

    def __len__(self):
        return len(self.items)

    def subset(self, set_name: str | None = None, timing: bool | None = None, limit: int | None = None):
        out = [it for it in self.items
               if (set_name is None or it.set == set_name)
               and (timing is None or bool(it.get("timing")) == timing)]
        return out[:limit] if limit else out

    def timing_items(self):
        return self.subset(timing=True)
