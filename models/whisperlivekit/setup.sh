#!/usr/bin/env bash
# Creates .venv (Python 3.12), installs pinned deps (whisperlivekit 0.2.28 + Sortformer extra, faster-whisper) + common, downloads Whisper large-v3-turbo and Sortformer v2.
set -euo pipefail
cd "$(dirname "$0")"
if command -v uv >/dev/null; then
  [ -x .venv/bin/python ] || uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
  uv pip install --python .venv/bin/python -e ../../common
else
  [ -x .venv/bin/python ] || python3.12 -m venv .venv
  .venv/bin/pip install -r requirements.txt -e ../../common
fi
.venv/bin/python -c "
from tsebench_common.paths import setup_caches; setup_caches()
import wlk_lib as W; W.load(); print('ok')"
