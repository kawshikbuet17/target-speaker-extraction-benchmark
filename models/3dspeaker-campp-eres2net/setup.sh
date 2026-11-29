#!/usr/bin/env bash
# Creates .venv, installs pinned deps + common, clones 3D-Speaker (speakerlab code) at a fixed commit,
# downloads the tested checkpoints from ModelScope into ../../cache/modelscope.
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=065629c313eaf1a01c65c640c46d77e61e9607b4
[ -d repo/.git ] || git clone -q https://github.com/modelscope/3D-Speaker.git repo
git -C repo checkout -q "$COMMIT"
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
import sd3_lib as s
for v in s.VARIANTS: s.load(v, 'cpu'); print('ok', v)"
