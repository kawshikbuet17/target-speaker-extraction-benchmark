#!/usr/bin/env bash
# Creates .venv, installs pinned deps + common, clones the Hush repo (prebuilt libweya_nc + ONNX bundle) at a fixed commit.
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=9f6414e91461a8f4bdf9840c0cdcdcb7da986339
if [ ! -d repo/.git ]; then
  GIT_LFS_SKIP_SMUDGE=0 git clone -q https://github.com/pulp-vision/Hush.git repo
fi
git -C repo checkout -q "$COMMIT"
git -C repo lfs pull 2>/dev/null || true
if command -v uv >/dev/null; then
  [ -x .venv/bin/python ] || uv venv --python 3.10 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
  uv pip install --python .venv/bin/python -e ../../common
else
  [ -x .venv/bin/python ] || python3.10 -m venv .venv
  .venv/bin/pip install -r requirements.txt -e ../../common
fi
.venv/bin/python -c "import hush_lib as h; nc = h.load(); print('ok, frame', nc.frame_length)"
