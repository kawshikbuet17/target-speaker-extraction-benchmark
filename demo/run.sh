#!/usr/bin/env bash
# Start the demo UI server.
#   Local only (default):  demo/run.sh                      -> http://127.0.0.1:8076 (use an SSH tunnel)
#   HTTPS on the network:  DEMO_HOST=0.0.0.0 DEMO_SSL_DIR=/path/with/fullchain.pem+privkey.pem [DEMO_TOKEN=<secret>] demo/run.sh
# GPU: set CUDA_DEVICE_ORDER / CUDA_VISIBLE_DEVICES in your shell (never hardcoded here).
set -euo pipefail
cd "$(dirname "$0")"
HOST=${DEMO_HOST:-127.0.0.1}
PORT=${DEMO_PORT:-8076}
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || echo "warning: CUDA_VISIBLE_DEVICES is not set; GPU models use the default GPU" >&2
if [ "$HOST" != "127.0.0.1" ] && [ -z "${DEMO_TOKEN:-}" ]; then
  echo "note: listening on $HOST without DEMO_TOKEN: anyone who can reach this port can use the demo" >&2
fi
[ -x .venv/bin/python ] || { uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt; }
SSL=()
if [ -n "${DEMO_SSL_DIR:-}" ]; then
  SSL=(--ssl-certfile "$DEMO_SSL_DIR/fullchain.pem" --ssl-keyfile "$DEMO_SSL_DIR/privkey.pem")
  openssl x509 -checkend 0 -noout -in "$DEMO_SSL_DIR/fullchain.pem" >/dev/null || echo "warning: the certificate in $DEMO_SSL_DIR has expired; browsers will warn" >&2
fi
exec .venv/bin/python -m uvicorn server:app --host "$HOST" --port "$PORT" "${SSL[@]}" --ws-max-size 33554432 --timeout-graceful-shutdown 3
