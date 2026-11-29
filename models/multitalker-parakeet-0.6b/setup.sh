#!/usr/bin/env bash
# Creates .venv (Python 3.12), installs pinned deps (NeMo Speech from git, torch 2.8.0) + common, downloads the multitalker ASR (2.4 GB) and Sortformer v2.1.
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
import mtp_lib as M; M.snapshot(M.ASR_REPO, ['*.nemo', '*.py', '*.md']); M.snapshot(M.DIAR_REPO, ['*.nemo']); print('ok')"
