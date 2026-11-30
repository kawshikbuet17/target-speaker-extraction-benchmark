#!/usr/bin/env bash
# Creates .venv (Python 3.10), clones SoloSpeech into repo/, installs pinned deps (torch 2.4.1) + the repo + common, downloads the weights (9.4 GB).
set -euo pipefail
cd "$(dirname "$0")"
[ -d repo ] || git clone https://github.com/WangHelin1997/SoloSpeech repo
git -C repo checkout -q dae8bec
if command -v uv >/dev/null; then
  [ -x .venv/bin/python ] || uv venv --python 3.10 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
  uv pip install --python .venv/bin/python --no-deps -e ../../common -e repo
else
  [ -x .venv/bin/python ] || python3.10 -m venv .venv
  .venv/bin/pip install -r requirements.txt && .venv/bin/pip install --no-deps -e ../../common -e repo
fi
.venv/bin/python -c "
from tsebench_common.paths import setup_caches; setup_caches()
import solo_lib as S; S.files(); print('ok')"
