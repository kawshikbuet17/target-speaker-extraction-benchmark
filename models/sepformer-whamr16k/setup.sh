#!/usr/bin/env bash
# Creates .venv (Python 3.10), installs pinned deps (SpeechBrain 1.1.1) + common.
# Weights (speechbrain/sepformer-whamr16k, ~113 MB used of 319 MB repo) download on first load into the HF cache.
set -euo pipefail
cd "$(dirname "$0")"
if command -v uv >/dev/null; then
  [ -x .venv/bin/python ] || uv venv --python 3.10 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
  uv pip install --python .venv/bin/python -e ../../common
else
  [ -x .venv/bin/python ] || python3.10 -m venv .venv
  .venv/bin/pip install -r requirements.txt -e ../../common
fi
.venv/bin/python -c "
from tsebench_common.paths import setup_caches; setup_caches()
import sb_lib as M; M.load('cpu'); print('ok')"
