#!/usr/bin/env bash
# Creates .venv (Python 3.10), installs pinned deps (pyannote.audio[separation] 3.3.2, torch 2.5.1) + common, downloads the gated models (needs HF_TOKEN).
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
import sep_lib as S; S.Sep('cpu'); print('ok')"
