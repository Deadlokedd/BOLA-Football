#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_DIR="${ROOT_DIR}/.run/pids"

if [[ ! -d "${PID_DIR}" ]]; then
  echo "No hay procesos gestionados por run_all.sh."
  exit 0
fi

stop_pid_file() {
  local pid_file="$1"
  local name
  name="$(basename "${pid_file}" .pid)"
  local pid
  pid="$(cat "${pid_file}")"

  if [[ -z "${pid}" ]]; then
    rm -f "${pid_file}"
    return 0
  fi

  if kill -0 "${pid}" >/dev/null 2>&1; then
    echo "[stop] ${name} (PID ${pid})"
    local pgid
    pgid="$(ps -o pgid= -p "${pid}" 2>/dev/null | tr -d ' ')"
    if [[ -n "${pgid}" ]] && [[ "${pgid}" != "1" ]]; then
      kill -TERM -- "-${pgid}" >/dev/null 2>&1 || true
    else
      kill "${pid}" >/dev/null 2>&1 || true
    fi
    for _ in $(seq 1 20); do
      if ! kill -0 "${pid}" >/dev/null 2>&1; then
        break
      fi
      sleep 0.2
    done
    if kill -0 "${pid}" >/dev/null 2>&1; then
      echo "  forzando cierre de ${name}"
      if [[ -n "${pgid:-}" ]] && [[ "${pgid}" != "1" ]]; then
        kill -KILL -- "-${pgid}" >/dev/null 2>&1 || true
      else
        kill -9 "${pid}" >/dev/null 2>&1 || true
      fi
    fi
  else
    echo "[skip] ${name} no estaba en ejecucion"
  fi

  rm -f "${pid_file}"
}

ORDER=(
  web_reflex
  upload
  youtube
  timecutter
  mqtt_broker
  test_rtsp
  mediamtx
)

for name in "${ORDER[@]}"; do
  pid_file="${PID_DIR}/${name}.pid"
  [[ -e "${pid_file}" ]] || continue
  stop_pid_file "${pid_file}"
done

for pid_file in "${PID_DIR}"/*.pid; do
  [[ -e "${pid_file}" ]] || continue
  stop_pid_file "${pid_file}"
done

echo "Servicios detenidos."
