#!/usr/bin/env bash
# Creates .venv, installs pinned deps + common, and fetches libc++ (needed by libten_vad.so)
# into .venv/libcxx without a system install (Ubuntu/Debian: apt-get download + dpkg -x).
set -euo pipefail
cd "$(dirname "$0")"
if command -v uv >/dev/null; then
  [ -x .venv/bin/python ] || uv venv --python 3.10 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
  uv pip install --python .venv/bin/python -e ../../common
else
  [ -x .venv/bin/python ] || python3.10 -m venv .venv
  .venv/bin/pip install -r requirements.txt -e ../../common
fi
if ! ldconfig -p | grep -q 'libc++.so.1'; then
  mkdir -p .venv/libcxx/debs
  (cd .venv/libcxx/debs && apt-get download libc++1-14 libc++abi1-14 libunwind-14)
  for d in .venv/libcxx/debs/*.deb; do dpkg -x "$d" .venv/libcxx; done
fi
# ONNX export of the same model, only used to count params
mkdir -p ../../cache/ten-vad
[ -f ../../cache/ten-vad/ten-vad.onnx ] || curl -sL -o ../../cache/ten-vad/ten-vad.onnx \
  https://raw.githubusercontent.com/TEN-framework/ten-vad/main/src/onnx_model/ten-vad.onnx
.venv/bin/python -c "import tenvad_lib; v = tenvad_lib.TenVad(256, 0.5); print('ok')"
