#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ ! -x "${ROOT_DIR}/.venv/bin/python" ]]; then
  echo "No existe ${ROOT_DIR}/.venv/bin/python. Crea primero el entorno web." >&2
  exit 1
fi

cleanup() {
  "${ROOT_DIR}/stop_all.sh" >/dev/null 2>&1 || true
}

trap cleanup EXIT

YOUTUBE_RTMP_URL="${YOUTUBE_RTMP_URL:-rtmp://localhost:1935}" \
YOUTUBE_STREAM_KEY="${YOUTUBE_STREAM_KEY:-browser-smoke}" \
  "${ROOT_DIR}/run_all.sh" streaming
"${ROOT_DIR}/.venv/bin/python" "${ROOT_DIR}/scripts/smoke_web_browser.py"
