#!/usr/bin/env bash
# Creates .venv (Python 3.11), installs ESPnet 202511 with torch 2.5.1 (newer ESPnet needs torch 2.14 / CUDA 13),
# installs common, downloads both checkpoints (not gated).
set -euo pipefail
cd "$(dirname "$0")"
if command -v uv >/dev/null; then
  [ -x .venv/bin/python ] || uv venv --python 3.11 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
  uv pip install --python .venv/bin/python -e ../../common
else
  [ -x .venv/bin/python ] || python3.11 -m venv .venv
  .venv/bin/pip install -r requirements.txt -e ../../common
fi
.venv/bin/python -c "
from tsebench_common.paths import setup_caches; setup_caches()
import tdsb_lib as T; print('ok', T.dirs())"
