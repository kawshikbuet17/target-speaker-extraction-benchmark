#!/usr/bin/env bash
# Creates .venv (Python 3.12), installs pinned deps (NeMo Speech from git, torch 2.8.0) + common, downloads the G-STAR Streaming Sortformer 8spk v0 weights.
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
import sortformer_lib as S; S.download('G-STAR-SA-ASR/gstar_streaming_sortformer_8spk_v0'); print('ok')"
