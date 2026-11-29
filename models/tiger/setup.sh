#!/usr/bin/env bash
# Creates .venv, installs pinned deps + common, and clones the TIGER code (look2hear) at a fixed commit.
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=9f18d4a10a7137e1ce8052cfb62215179f1287b6
if [ ! -d repo/.git ]; then
  git clone -q https://github.com/JusperLee/TIGER.git repo
fi
git -C repo checkout -q "$COMMIT"
if command -v uv >/dev/null; then
  [ -x .venv/bin/python ] || uv venv --python 3.10 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
  uv pip install --python .venv/bin/python -e ../../common
else
  [ -x .venv/bin/python ] || python3.10 -m venv .venv
  .venv/bin/pip install -r requirements.txt -e ../../common
fi
.venv/bin/python -c "import sys; sys.path.insert(0, 'repo'); import look2hear.models; print('ok')"
