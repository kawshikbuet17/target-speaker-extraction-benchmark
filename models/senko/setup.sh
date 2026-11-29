#!/usr/bin/env bash
# Creates .venv (Python 3.11), clones Senko at a fixed commit, installs it with the [nvidia] extras
# (torch 2.8 + RAPIDS cuML/cuDF; needs gcc + cmake for the C++ fbank extractor), pinned by requirements.txt.
# The venv is about 11 GB because of RAPIDS.
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=1bcb09041bfa170b4a5a4b0af92f66eff76204d5
[ -d repo/.git ] || git clone -q https://github.com/narcotic-sh/senko.git repo
git -C repo checkout -q "$COMMIT"
[ -x .venv/bin/python ] || uv venv --python 3.11 .venv
UV_HTTP_TIMEOUT=900 uv pip install --python .venv/bin/python -r requirements.txt "./repo[nvidia]"
uv pip install --python .venv/bin/python -e ../../common
.venv/bin/python -c "import senko, torch; print('ok, cuda', torch.cuda.is_available())"
