#!/usr/bin/env bash
# Creates .venv, installs pinned deps + common, downloads the ONNX models (k2-fsa GitHub releases) to ../../cache/sherpa-onnx.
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
C=../../cache/sherpa-onnx
mkdir -p "$C"
REL=https://github.com/k2-fsa/sherpa-onnx/releases/download
if [ ! -f "$C/sherpa-onnx-pyannote-segmentation-3-0/model.onnx" ]; then
  curl -sL -o "$C/seg.tar.bz2" "$REL/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
  tar -xjf "$C/seg.tar.bz2" -C "$C" && rm "$C/seg.tar.bz2"
fi
[ -f "$C/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx" ] || curl -sL -o "$C/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx" \
  "$REL/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
.venv/bin/python -c "import sherpa_lib as s; s.Diarizer(); print('ok')"
