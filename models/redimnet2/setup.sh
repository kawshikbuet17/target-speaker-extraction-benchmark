#!/usr/bin/env bash
# Creates .venv, installs pinned deps + common, and pre-downloads the tested checkpoints (B0, B2, B6; vox2, lm).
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
import redimnet2_lib as rl
for b in ['b0', 'b2', 'b6']: rl.load(b, 'cpu'); print('ok', b)"
