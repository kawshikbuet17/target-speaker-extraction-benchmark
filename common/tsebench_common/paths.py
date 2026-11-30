"""Repo-relative paths and cache setup (no absolute paths in committed files)."""
from __future__ import annotations

import os
from pathlib import Path


def repo_root(start: str | Path | None = None) -> Path:
    """Walk up from `start` (default: cwd) to the folder holding common/ and scripts/."""
    p = Path(start or os.getcwd()).resolve()
    for q in [p, *p.parents]:
        if (q / "common" / "pyproject.toml").exists() and (q / "scripts").is_dir():
            return q
    raise FileNotFoundError("repo root not found (looked for common/pyproject.toml)")


def setup_caches(root: str | Path | None = None) -> Path:
    """Point HF / torch caches at <repo>/cache (gitignored) unless already set.

    HF_HOME also moves into the repo cache, so a saved HF login in the user's
    home is never picked up: tokens come only from the HF_TOKEN env var.
    """
    root = Path(root) if root else repo_root()
    cache = root / "cache"
    os.environ.setdefault("HF_HOME", str(cache / "hf_home"))
    os.environ.setdefault("HF_HUB_CACHE", str(cache / "hf"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(cache / "hf_datasets"))
    os.environ.setdefault("TORCH_HOME", str(cache / "torch"))
    os.environ.setdefault("MODELSCOPE_CACHE", str(cache / "modelscope"))
    os.environ.setdefault("NEMO_CACHE_DIR", str(cache / "nemo"))
    os.environ.setdefault("PYANNOTE_CACHE", str(cache / "pyannote"))  # pyannote.audio 3.x ignores HF_HUB_CACHE
    return cache
