#!/usr/bin/env bash
# Creates .venv (Python 3.11), installs pinned deps (pip voxlock 1.3.1) + common, downloads int8 and fp32 models.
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
import vlk_lib as V; V.load('int8'); V.load('fp32'); print('ok')"
