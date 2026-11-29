#!/usr/bin/env bash
# Creates .venv (Python 3.10), installs pinned deps + common, clones ClearerVoice-Studio (model code) into repo/, downloads the SpEx+ checkpoint.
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
[ -d repo ] || git clone https://github.com/modelscope/ClearerVoice-Studio repo
git -C repo checkout -q 6b3774d
.venv/bin/python -c "
from tsebench_common.paths import setup_caches; setup_caches()
import cvs_lib as C; C.load('cpu'); print('ok')"
