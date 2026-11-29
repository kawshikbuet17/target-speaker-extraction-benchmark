#!/usr/bin/env bash
# Creates .venv, installs pinned deps + common, clones FS-EEND (LS-EEND code) at a fixed commit,
# downloads the DIHARD III checkpoint from Google Drive (gdown) to ../../cache/ls-eend.
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=adcdde1327bc731cc4e718aa009b8d78317388e5
[ -d repo/.git ] || git clone -q https://github.com/Audio-WestlakeU/FS-EEND.git repo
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
import lseend_lib as L; print('ok', L.ckpt_path())"
