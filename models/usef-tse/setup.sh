#!/usr/bin/env bash
# Creates .venv, installs pinned deps + common, clones USEF-TSE code at a fixed commit, downloads the WHAM! checkpoint.
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=bdaeb3609735b3a9dbedd1b0625343826f2cb5fe
[ -d repo/.git ] || git clone -q https://github.com/ZBang/USEF-TSE.git repo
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
import usef_lib as U; U.load('cpu'); print('ok')"
