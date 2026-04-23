#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-all}"

remove_path() {
  local target="$1"
  if [[ -e "${target}" ]]; then
    echo "[clean] ${target}"
    rm -rf "${target}"
  fi
}

clean_runtime() {
  remove_path "${ROOT_DIR}/.run"
  remove_path "${ROOT_DIR}/.states"
  remove_path "${ROOT_DIR}/web/Web/.states"
  remove_path "${ROOT_DIR}/vision/.pytest_cache"

  find "${ROOT_DIR}" \
    \( -path "${ROOT_DIR}/.git" -o -path "${ROOT_DIR}/.venv" -o -path "${ROOT_DIR}/vision/venv" -o -path "${ROOT_DIR}/web/Web/.web" \) -prune \
    -o -type d -name "__pycache__" -print \
    | while read -r cache_dir; do
        remove_path "${cache_dir}"
      done
}

clean_results() {
  remove_path "${ROOT_DIR}/data/results"
  remove_path "${ROOT_DIR}/data/preload/locks"
  if [[ -d "${ROOT_DIR}/data/preload" ]]; then
    find "${ROOT_DIR}/data/preload" \
      -maxdepth 1 \
      \( -type f \( -name 'pitch_pairs_*.json' -o -name 'team_profile_*.json' \) \
      -o -type d -name 'calibration_artifacts_*' \) \
      -print \
      | while read -r preload_path; do
          remove_path "${preload_path}"
        done
  fi
}

clean_web_build() {
  remove_path "${ROOT_DIR}/web/Web/.web"
}

case "${MODE}" in
  runtime)
    clean_runtime
    ;;
  results)
    clean_results
    ;;
  web-build)
    clean_web_build
    ;;
  all)
    clean_runtime
    clean_results
    clean_web_build
    ;;
  *)
    echo "Uso: $0 [runtime|results|web-build|all]" >&2
    exit 1
    ;;
esac
