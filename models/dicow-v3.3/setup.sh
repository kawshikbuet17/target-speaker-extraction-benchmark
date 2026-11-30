#!/usr/bin/env bash
# Creates .venv (Python 3.11), installs pinned deps (transformers 4.55, torch 2.5.1) + common, downloads DiCoW v3.3 (3.6 GB).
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
import dicow_lib as D; D.load('cpu'); print('ok')"
