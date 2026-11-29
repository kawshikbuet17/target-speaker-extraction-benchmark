#!/usr/bin/env bash
# Shared scoring env: faster-whisper, jiwer, SI-SDR, EER, SpeechBrain ECAPA (pick embedding).
set -euo pipefail
cd "$(dirname "$0")"
if command -v uv >/dev/null; then
  [ -x .venv/bin/python ] || uv venv --python 3.10 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
  uv pip install --python .venv/bin/python -e ../common
else
  [ -x .venv/bin/python ] || python3.10 -m venv .venv
  .venv/bin/pip install -r requirements.txt
  .venv/bin/pip install -e ../common
fi
.venv/bin/python -c "import faster_whisper, jiwer, speechbrain, torch; print('eval env ok, cuda:', torch.cuda.is_available())"
