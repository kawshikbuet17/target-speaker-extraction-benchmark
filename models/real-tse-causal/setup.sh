#!/usr/bin/env bash
# Creates .venv (Python 3.10), clones REAL-TSE/wesep-real-tse into repo/, installs pinned deps (torch 2.7.1) + common,
# downloads the 4 baseline checkpoints from the Google Drive link in the repo README into ../../cache/real-tse/x/.
set -euo pipefail
cd "$(dirname "$0")"
[ -d repo ] || git clone https://github.com/REAL-TSE/wesep-real-tse repo
git -C repo checkout -q d9ed77d
if command -v uv >/dev/null; then
  [ -x .venv/bin/python ] || uv venv --python 3.10 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
  uv pip install --python .venv/bin/python --no-deps -e ../../common -e repo
else
  [ -x .venv/bin/python ] || python3.10 -m venv .venv
  .venv/bin/pip install -r requirements.txt && .venv/bin/pip install --no-deps -e ../../common -e repo
fi
C=../../cache/real-tse
if [ ! -f "$C/x/tfmap_context_causal_100/avg_model.pt" ]; then
  mkdir -p "$C/x"
  .venv/bin/gdown 1M4UqK2A2EeHmQ0pCevYqBgaYn3RvklgC -O "$C/pretrained.zip"
  unzip -q -o "$C/pretrained.zip" -d "$C/x" && rm "$C/pretrained.zip"
fi
.venv/bin/python -c "
from tsebench_common.paths import setup_caches; setup_caches()
import rt_lib as C; C.load('tfmap_context_causal_100', 'cpu'); print('ok')"
