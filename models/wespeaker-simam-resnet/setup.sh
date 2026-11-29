#!/usr/bin/env bash
# Creates .venv (Python 3.11), installs pinned deps (onnxruntime-gpu 1.26 needs Python >= 3.11) + common,
# downloads the two ONNX models from the WeSpeaker ModelScope mirror (wenet.org.cn did not respond).
set -euo pipefail
cd "$(dirname "$0")"
if command -v uv >/dev/null; then
  [ -x .venv/bin/python ] || uv venv --python 3.11 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
  uv pip install --python .venv/bin/python -e ../../common
else
  [ -x .venv/bin/python ] || python3.11 -m venv .venv
  .venv/bin/pip install -r requirements.txt -e ../../common
fi
C=../../cache/wespeaker
mkdir -p "$C"
for f in voxblink2_samresnet34_ft.onnx voxblink2_samresnet100_ft.onnx; do
  if [ ! -f "$C/$f" ]; then
    url=$(curl -s "https://modelscope.cn/api/v1/datasets/wenet/wespeaker_pretrained_models/oss/tree" | \
          .venv/bin/python -c "import json,sys; print([x['Url'] for x in json.load(sys.stdin)['Data'] if x['Key']=='$f'][0])")
    curl -sL -o "$C/$f" "$url"
  fi
done
.venv/bin/python -c "import wsv_lib as w; w.load('r34','cpu'); w.load('r100','cpu'); print('ok')"
