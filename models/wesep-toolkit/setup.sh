#!/usr/bin/env bash
# Creates .venv (Python 3.10), clones wenet-e2e/wesep (branch wesep_2024) into repo/, installs pinned deps (torch 2.5.1)
# + common, downloads the pretrained English model (bsrnn_ecapa_vox1, 262 MB) from the branch's model hub URL.
set -euo pipefail
cd "$(dirname "$0")"
[ -d repo ] || git clone -b wesep_2024 https://github.com/wenet-e2e/wesep repo
git -C repo checkout -q 4c899c4
if command -v uv >/dev/null; then
  [ -x .venv/bin/python ] || uv venv --python 3.10 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
  uv pip install --python .venv/bin/python --no-deps -e ../../common -e repo
else
  [ -x .venv/bin/python ] || python3.10 -m venv .venv
  .venv/bin/pip install -r requirements.txt && .venv/bin/pip install --no-deps -e ../../common -e repo
fi
C=../../cache/wesep
if [ ! -f "$C/x/avg_model.pt" ]; then
  mkdir -p "$C/x"
  curl -L -o "$C/bsrnn_ecapa_vox1.tar.gz" "https://www.modelscope.cn/datasets/wenet/wesep_pretrained_models/resolve/master/bsrnn_ecapa_vox1.tar.gz"
  tar xzf "$C/bsrnn_ecapa_vox1.tar.gz" -C "$C/x" && rm "$C/bsrnn_ecapa_vox1.tar.gz"
fi
.venv/bin/python -c "
from tsebench_common.paths import setup_caches; setup_caches()
import ws_lib as C; C.load('bsrnn_ecapa_vox1', 'cpu'); print('ok')"
