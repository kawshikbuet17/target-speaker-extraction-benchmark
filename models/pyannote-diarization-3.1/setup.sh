#!/usr/bin/env bash
# Creates .venv, installs pinned deps + common, downloads the gated weights.
# Needs: HF_TOKEN exported, and the conditions accepted at https://huggingface.co/pyannote/speaker-diarization-3.1 and https://huggingface.co/pyannote/segmentation-3.0
set -euo pipefail
cd "$(dirname "$0")"
: "${HF_TOKEN:?export HF_TOKEN first (gated model)}"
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
import pdiar_lib as s; s.Pipe("cpu"); print("ok")"
