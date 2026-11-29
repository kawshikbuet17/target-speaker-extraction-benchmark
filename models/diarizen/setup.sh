#!/usr/bin/env bash
# Creates .venv (Python 3.10, torch 2.1.1 as pinned by DiariZen), clones DiariZen at a fixed commit and installs it
# together with its bundled pyannote-audio fork; downloads Base and Large checkpoints (not gated).
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=844f5555b0a98acd0931511fc641a8c5b8ba92c7
[ -d repo/.git ] || git clone -q https://github.com/BUTSpeechFIT/DiariZen.git repo
git -C repo checkout -q "$COMMIT"
[ -x .venv/bin/python ] || uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python -e ../../common
.venv/bin/python -c "
from tsebench_common.paths import setup_caches; setup_caches()
import dz_lib as d; d.Pipe('cpu','base'); d.Pipe('cpu','large'); print('ok')"
