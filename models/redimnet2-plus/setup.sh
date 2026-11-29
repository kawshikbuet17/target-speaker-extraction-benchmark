#!/usr/bin/env bash
# Creates .venv, installs pinned deps + common, clones the ReDimNet2+ code (asv package) at a fixed commit,
# downloads the checkpoint (not gated).
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=2a8d6dbd6d85e337a20b1d74ed3323c44bff86c5
[ -d repo/.git ] || git clone -q https://github.com/lab260ru/redimnet2-plus.git repo
git -C repo checkout -q "$COMMIT"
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
import rdp_lib as w; w.load('cpu'); print('ok')"
