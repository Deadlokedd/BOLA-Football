#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="${ROOT_DIR}/.run"
PID_DIR="${RUN_DIR}/pids"
LOG_DIR="${RUN_DIR}/logs"
ENV_FILE="${RUN_DIR}/last_env.sh"
PREFLIGHT_HELPER="${ROOT_DIR}/scripts/run_all_preflight.sh"

MODE="local"
PRECHECK_ONLY=0
STARTED_SERVICES=()
RESERVED_PORTS=()

# Fuente operativa unica del proyecto.
INPUT_VIDEO_PATH="${ROOT_DIR}/data/raw/videos/04_15_05_15_campo_mosende.mp4"
INPUT_TARGET_SEC="91"

usage() {
  cat <<'EOF'
Uso:
  ./run_all.sh [local|streaming] [--preflight-only]

Modos:
  local                  Arranca web y microservicios usando el video local por defecto.
  streaming              Arranca MediaMTX y publica ese video local por RTSP/WebRTC.

Opciones:
  --local                Alias de "local".
  --streaming            Alias de "streaming".
  --preflight-only       Valida runtimes y dependencias sin arrancar servicios.
  -h, --help             Muestra esta ayuda.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    local|--local)
      MODE="local"
      ;;
    streaming|--streaming)
      MODE="streaming"
      ;;
    --preflight-only)
      PRECHECK_ONLY=1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Opcion no reconocida: $1" >&2
      usage
      exit 1
      ;;
  esac
  shift
done

mkdir -p "${PID_DIR}" "${LOG_DIR}"
RUN_ALL_PREFLIGHT_LOG="${LOG_DIR}/preflight.log"
: > "${RUN_ALL_PREFLIGHT_LOG}"

if [[ ! -f "${PREFLIGHT_HELPER}" ]]; then
  echo "No existe ${PREFLIGHT_HELPER}" >&2
  exit 1
fi

# shellcheck source=/dev/null
source "${PREFLIGHT_HELPER}"

WEB_VENV_PYTHON="${ROOT_DIR}/.venv/bin/python"
WEB_VENV_REFLEX="${ROOT_DIR}/.venv/bin/reflex"

if [[ ! -x "${WEB_VENV_PYTHON}" ]]; then
  echo "No existe ${WEB_VENV_PYTHON}. Crea primero el entorno .venv." >&2
  exit 1
fi

if [[ ! -x "${WEB_VENV_REFLEX}" ]]; then
  echo "No existe ${WEB_VENV_REFLEX}. Instala Reflex en .venv." >&2
  exit 1
fi

export VISION_PYTHON_EXECUTABLE="$(resolve_vision_python_executable "${ROOT_DIR}")"
log_selected_runtimes "${WEB_VENV_PYTHON}" "${VISION_PYTHON_EXECUTABLE}"
preflight_web_runtime "${WEB_VENV_PYTHON}"
preflight_vision_runtime "${VISION_PYTHON_EXECUTABLE}"
log_preflight "[preflight] Dependencias de web y vision verificadas correctamente."

if [[ -z "${INPUT_VIDEO_PATH}" ]]; then
  echo "INPUT_VIDEO_PATH no está configurada en run_all.sh" >&2
  exit 1
fi

if [[ ! -f "${INPUT_VIDEO_PATH}" ]]; then
  echo "No existe INPUT_VIDEO_PATH=${INPUT_VIDEO_PATH}" >&2
  exit 1
fi

if [[ "${PRECHECK_ONLY}" -eq 1 ]]; then
  cat <<EOF

Preflight OK.
  WEB_VENV_PYTHON=${WEB_VENV_PYTHON}
  VISION_PYTHON_EXECUTABLE=${VISION_PYTHON_EXECUTABLE}
  Log: ${RUN_ALL_PREFLIGHT_LOG}
EOF
  exit 0
fi

is_running() {
  local pid_file="$1"
  if [[ ! -f "${pid_file}" ]]; then
    return 1
  fi
  local pid
  pid="$(cat "${pid_file}")"
  if [[ -z "${pid}" ]]; then
    return 1
  fi
  kill -0 "${pid}" >/dev/null 2>&1
}

port_is_listening() {
  local port="$1"
  ss -ltn "( sport = :${port} )" 2>/dev/null | tail -n +2 | grep -q 'LISTEN'
}

port_is_reserved() {
  local port="$1"
  local reserved
  for reserved in "${RESERVED_PORTS[@]}"; do
    if [[ "${reserved}" == "${port}" ]]; then
      return 0
    fi
  done
  return 1
}

reserve_port() {
  local port="$1"
  if [[ -n "${port}" ]] && ! port_is_reserved "${port}"; then
    RESERVED_PORTS+=("${port}")
  fi
}

pid_file_owns_port() {
  local pid_file="$1"
  local port="$2"
  if ! is_running "${pid_file}"; then
    return 1
  fi
  local pid
  pid="$(cat "${pid_file}")"
  ss -ltnp "( sport = :${port} )" 2>/dev/null | grep -q "pid=${pid},"
}

pid_file_group_owns_port() {
  local pid_file="$1"
  local port="$2"
  if ! is_running "${pid_file}"; then
    return 1
  fi

  local pid
  pid="$(cat "${pid_file}")"
  local target_pgid
  target_pgid="$(ps -o pgid= -p "${pid}" 2>/dev/null | tr -d ' ')"
  [[ -n "${target_pgid}" ]] || return 1

  local port_pids
  local candidate_pid
  local candidate_pgid
  port_pids="$(
    ss -ltnp "( sport = :${port} )" 2>/dev/null \
      | grep -o 'pid=[0-9]\+' \
      | cut -d= -f2 \
      | sort -u
  )"

  for candidate_pid in ${port_pids}; do
    candidate_pgid="$(ps -o pgid= -p "${candidate_pid}" 2>/dev/null | tr -d ' ')"
    if [[ -n "${candidate_pgid}" ]] && [[ "${candidate_pgid}" == "${target_pgid}" ]]; then
      return 0
    fi
  done

  return 1
}

saved_env_value() {
  local key="$1"
  if [[ ! -f "${ENV_FILE}" ]]; then
    return 1
  fi
  python3 - "${ENV_FILE}" "${key}" <<'PY'
import pathlib
import re
import sys

env_file = pathlib.Path(sys.argv[1])
key = sys.argv[2]
pattern = re.compile(r'^export\s+([A-Za-z_][A-Za-z0-9_]*)="(.*)"$')

for raw_line in env_file.read_text(encoding="utf-8").splitlines():
    match = pattern.match(raw_line.strip())
    if match and match.group(1) == key:
        print(match.group(2))
        break
PY
}

find_free_port() {
  local candidate="$1"
  while port_is_listening "${candidate}" || port_is_reserved "${candidate}"; do
    candidate=$((candidate + 1))
  done
  echo "${candidate}"
}

resolve_port() {
  local result_var="$1"
  local env_var_name="$2"
  local default_port="$3"
  local service_name="$4"
  local pid_file="$5"
  local configured="${!env_var_name:-}"
  local saved_port=""
  local chosen_port=""

  if is_running "${pid_file}"; then
    saved_port="$(saved_env_value "${env_var_name}" || true)"
    if [[ -n "${saved_port}" ]] && port_is_listening "${saved_port}"; then
      reserve_port "${saved_port}"
      printf -v "${result_var}" '%s' "${saved_port}"
      return 0
    fi
  fi

  if [[ -n "${configured}" ]]; then
    if port_is_reserved "${configured}"; then
      echo "El puerto ${configured} para ${service_name} ya ha sido reservado por otro servicio en este arranque." >&2
      exit 1
    fi
    if port_is_listening "${configured}" && ! pid_file_group_owns_port "${pid_file}" "${configured}"; then
      echo "El puerto ${configured} para ${service_name} ya esta en uso. Cambia ${env_var_name} o libera el puerto." >&2
      exit 1
    fi
    chosen_port="${configured}"
  elif port_is_listening "${default_port}" && pid_file_group_owns_port "${pid_file}" "${default_port}"; then
    chosen_port="${default_port}"
  else
    chosen_port="$(find_free_port "${default_port}")"
  fi

  reserve_port "${chosen_port}"
  printf -v "${result_var}" '%s' "${chosen_port}"
}

ensure_static_port_available() {
  local port="$1"
  local service_name="$2"
  local pid_file="$3"
  if port_is_listening "${port}" && ! pid_file_owns_port "${pid_file}" "${port}"; then
    echo "El puerto fijo ${port} para ${service_name} ya esta en uso. Libera el puerto antes de arrancar." >&2
    exit 1
  fi
}

export VISION_ALLOW_GUI_IF_NEEDED="${VISION_ALLOW_GUI_IF_NEEDED:-1}"
export VISION_APPLY_LENS_CORRECTION="${VISION_APPLY_LENS_CORRECTION:-0}"
export VISION_SOURCE_ID="${VISION_SOURCE_ID:-camara_principal}"
export MEDIA_STREAM_PATH="${MEDIA_STREAM_PATH:-video}"
export MEDIA_WEBRTC_BASE_URL="${MEDIA_WEBRTC_BASE_URL:-http://localhost:8889}"
export SOURCE_RTSP_URL="${SOURCE_RTSP_URL:-rtsp://localhost:8554/${MEDIA_STREAM_PATH}}"
export INPUT_VIDEO_PATH
export INPUT_TARGET_SEC
YOUTUBE_SOURCE_INPUT="${YOUTUBE_SOURCE_INPUT:-${INPUT_VIDEO_PATH}}"
export YOUTUBE_RTMP_URL="${YOUTUBE_RTMP_URL:-rtmps://a.rtmps.youtube.com/live2}"
export YOUTUBE_STREAM_KEY="${YOUTUBE_STREAM_KEY:-}"
if [[ "${YOUTUBE_RTMP_URL}" == "rtmp://a.rtmp.youtube.com/live2" ]]; then
  export YOUTUBE_RTMP_URL="rtmps://a.rtmps.youtube.com/live2"
fi
if [[ "${MODE}" == "streaming" ]]; then
  export YOUTUBE_AUTO_START="${YOUTUBE_AUTO_START:-1}"
else
  export YOUTUBE_AUTO_START="${YOUTUBE_AUTO_START:-0}"
fi
export LIVE_BUFFER_CATEGORY="${LIVE_BUFFER_CATEGORY:-directo}"
export ARBITRATION_BUFFER_CATEGORY="${ARBITRATION_BUFFER_CATEGORY:-arbitraje}"
export LIVE_BUFFER_WINDOW_SECONDS="${LIVE_BUFFER_WINDOW_SECONDS:-120}"
export LIVE_BUFFER_PUBLISH_PUBLIC_CLIP="${LIVE_BUFFER_PUBLISH_PUBLIC_CLIP:-0}"
export VISION_LIVE_MAX_PROCESS_FPS="${VISION_LIVE_MAX_PROCESS_FPS:-5}"
export PREVIEW_ENCODE_FPS="${PREVIEW_ENCODE_FPS:-4}"
export WEB_STATUS_POLL_SECONDS="${WEB_STATUS_POLL_SECONDS:-2}"
export WEB_LIBRARY_DEBOUNCE_MS="${WEB_LIBRARY_DEBOUNCE_MS:-250}"
export STREAM_MAX_WIDTH="${STREAM_MAX_WIDTH:-1280}"
export STREAM_FPS="${STREAM_FPS:-20}"
# Reflex hot-reload only compares exclude entries by samefile against direct children of the
# app dir (web/Web), so we must exclude the whole assets/ — otherwise saved MP4s in assets/videos
# trigger a backend reload that resets VideoState.biblioteca mid-save.
export REFLEX_HOT_RELOAD_EXCLUDE_PATHS="${REFLEX_HOT_RELOAD_EXCLUDE_PATHS:-${ROOT_DIR}/web/Web/assets}"
resolve_port MQTT_PORT MQTT_PORT 1883 "MQTT broker" "${PID_DIR}/mqtt_broker.pid"
resolve_port TIMECUTTER_PORT TIMECUTTER_PORT 8001 "Timecutter" "${PID_DIR}/timecutter.pid"
resolve_port UPLOAD_PORT UPLOAD_PORT 8002 "Upload" "${PID_DIR}/upload.pid"
resolve_port YOUTUBE_SERVICE_PORT YOUTUBE_SERVICE_PORT 8003 "YouTube relay" "${PID_DIR}/youtube.pid"
resolve_port REFLEX_FRONTEND_PORT REFLEX_FRONTEND_PORT 9094 "Reflex frontend" "${PID_DIR}/web_reflex.pid"
resolve_port REFLEX_BACKEND_PORT REFLEX_BACKEND_PORT 9095 "Reflex backend" "${PID_DIR}/web_reflex.pid"
export MQTT_PORT
export TIMECUTTER_PORT
export UPLOAD_PORT
export YOUTUBE_SERVICE_PORT
export REFLEX_FRONTEND_PORT
export REFLEX_BACKEND_PORT
if [[ "${REFLEX_BACKEND_PORT}" == "${REFLEX_FRONTEND_PORT}" ]]; then
  export REFLEX_BACKEND_PORT="$(find_free_port $((REFLEX_BACKEND_PORT + 1)))"
  reserve_port "${REFLEX_BACKEND_PORT}"
fi
export YOUTUBE_SERVICE_URL="http://localhost:${YOUTUBE_SERVICE_PORT}"
export TIMECUTTER_SERVICE_URL="http://localhost:${TIMECUTTER_PORT}"
export UPLOAD_SERVICE_URL="http://localhost:${UPLOAD_PORT}"
PREVIEW_STREAM_URL="${MEDIA_WEBRTC_BASE_URL%/}/${MEDIA_STREAM_PATH#/}/"

clear_arbitration_clips() {
  local saved_dir="${ROOT_DIR}/web/Web/assets/videos/${ARBITRATION_BUFFER_CATEGORY}"
  mkdir -p "${saved_dir}"
  find "${saved_dir}" -maxdepth 1 -type f \
    \( -name 'clip_arbitraje_*.mp4' -o -name '.*.tmp.mp4' -o -name '.clip_arbitraje_*.tmp.mp4' \) \
    -delete 2>/dev/null || true
  find "${ROOT_DIR}/.run" -maxdepth 2 -type f \
    \( -name '.clip_arbitraje_*.tmp.mp4' -o -name 'clip_arbitraje_manifest.txt' \) \
    -delete 2>/dev/null || true
}

cleanup_stale_pid() {
  local pid_file="$1"
  if [[ -f "${pid_file}" ]] && ! is_running "${pid_file}"; then
    rm -f "${pid_file}"
  fi
}

sanitize_reflex_build_dir() {
  local web_build_dir="${ROOT_DIR}/web/Web/.web"
  if [[ ! -e "${web_build_dir}" ]]; then
    return 0
  fi

  if find "${web_build_dir}" ! -writable -print -quit 2>/dev/null | grep -q .; then
    local backup_dir="${web_build_dir}_root_owned_backup_$(date +%Y%m%d_%H%M%S)"
    if mv "${web_build_dir}" "${backup_dir}" 2>/dev/null; then
      echo "[warn] Se ha apartado ${web_build_dir} por permisos incompatibles."
      echo "       Backup generado en ${backup_dir}"
      return 0
    fi

    echo "[error] ${web_build_dir} contiene artefactos sin permisos de escritura." >&2
    echo "        Ejecutaste Reflex con sudo anteriormente. Borra ese directorio o cambia su propietario antes de continuar." >&2
    exit 1
  fi
}

wait_for_service_ready() {
  local name="$1"
  local pid_file="$2"
  local ports_csv="$3"
  local timeout_seconds="$4"
  local log_file="$5"
  local deadline=$((SECONDS + timeout_seconds))
  local stable_checks=0

  while (( SECONDS < deadline )); do
    if ! is_running "${pid_file}"; then
      echo "[error] ${name} termino durante el arranque. Revisa ${log_file}" >&2
      tail -n 40 "${log_file}" >&2 || true
      rm -f "${pid_file}"
      return 1
    fi

    if [[ -z "${ports_csv}" ]]; then
      stable_checks=$((stable_checks + 1))
      if (( stable_checks >= 5 )); then
        return 0
      fi
      sleep 0.2
      continue
    fi

    local all_ports_ready=1
    local port
    IFS=',' read -r -a ports <<< "${ports_csv}"
    for port in "${ports[@]}"; do
      if ! port_is_listening "${port}"; then
        all_ports_ready=0
        break
      fi
      if ! pid_file_group_owns_port "${pid_file}" "${port}"; then
        all_ports_ready=0
        break
      fi
    done
    if (( all_ports_ready == 1 )); then
      return 0
    fi

    sleep 0.2
  done

  echo "[error] ${name} no estuvo listo a tiempo. Revisa ${log_file}" >&2
  tail -n 40 "${log_file}" >&2 || true
  return 1
}

stop_started_services() {
  local idx
  for ((idx=${#STARTED_SERVICES[@]}-1; idx>=0; idx--)); do
    local name="${STARTED_SERVICES[$idx]}"
    local pid_file="${PID_DIR}/${name}.pid"
    [[ -f "${pid_file}" ]] || continue
    local pid
    pid="$(cat "${pid_file}")"
    [[ -n "${pid}" ]] || continue

    local pgid
    pgid="$(ps -o pgid= -p "${pid}" 2>/dev/null | tr -d ' ')"
    if [[ -n "${pgid}" ]] && [[ "${pgid}" != "1" ]]; then
      kill -TERM -- "-${pgid}" >/dev/null 2>&1 || true
      sleep 0.5
      kill -KILL -- "-${pgid}" >/dev/null 2>&1 || true
    else
      kill "${pid}" >/dev/null 2>&1 || true
    fi
    rm -f "${pid_file}"
  done
}

trap 'stop_started_services' ERR

start_service() {
  local name="$1"
  local workdir="$2"
  local ports_csv="$3"
  local timeout_seconds="$4"
  shift 4
  local pid_file="${PID_DIR}/${name}.pid"
  local log_file="${LOG_DIR}/${name}.log"

  cleanup_stale_pid "${pid_file}"
  if is_running "${pid_file}"; then
    echo "[skip] ${name} ya esta en ejecucion (PID $(cat "${pid_file}"))"
    return 0
  fi

  : > "${log_file}"
  echo "[start] ${name}"
  (
    cd "${workdir}"
    nohup setsid "$@" < /dev/null >"${log_file}" 2>&1 &
    echo $! >"${pid_file}"
  )

  if wait_for_service_ready "${name}" "${pid_file}" "${ports_csv}" "${timeout_seconds}" "${log_file}"; then
    STARTED_SERVICES+=("${name}")
    echo "  PID $(cat "${pid_file}") | log: ${log_file}"
    return 0
  fi

  return 1
}

clear_arbitration_clips

if [[ "${MODE}" == "streaming" ]]; then
  if [[ ! -x "${ROOT_DIR}/web/microservicio_streaming/mediamtx" ]]; then
    echo "No existe web/microservicio_streaming/mediamtx" >&2
    exit 1
  fi
  if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "ffmpeg no esta disponible para preparar el streaming local." >&2
    exit 1
  fi
  ensure_static_port_available 8554 "MediaMTX RTSP" "${PID_DIR}/mediamtx.pid"
  ensure_static_port_available 1935 "MediaMTX RTMP" "${PID_DIR}/mediamtx.pid"
  ensure_static_port_available 8889 "MediaMTX WebRTC" "${PID_DIR}/mediamtx.pid"
  ensure_static_port_available 9997 "MediaMTX API" "${PID_DIR}/mediamtx.pid"
  start_service \
    "mediamtx" "${ROOT_DIR}/web/microservicio_streaming" "8554,1935,8889,9997" 10 \
    "${ROOT_DIR}/web/microservicio_streaming/mediamtx"
  start_service \
    "test_rtsp" "${ROOT_DIR}" "" 5 \
    ffmpeg -stream_loop -1 -re -i "${INPUT_VIDEO_PATH}" -an \
      -vf "scale='min(${STREAM_MAX_WIDTH},iw)':-2:flags=lanczos,fps=${STREAM_FPS}" \
      -c:v libx264 -preset veryfast -tune zerolatency -pix_fmt yuv420p \
      -profile:v high -level 4.1 -bf 0 -g "${STREAM_FPS}" \
      -maxrate 3500k -bufsize 7000k -rtsp_transport tcp \
      -f rtsp "${SOURCE_RTSP_URL}"
  YOUTUBE_SOURCE_INPUT="${SOURCE_RTSP_URL}"
fi

start_service \
  "mqtt_broker" "${ROOT_DIR}" "${MQTT_PORT}" 10 \
  env MQTT_PORT="${MQTT_PORT}" \
  "${WEB_VENV_PYTHON}" -m mqtt.mqtt_broker

start_service \
  "timecutter" "${ROOT_DIR}" "${TIMECUTTER_PORT}" 15 \
  env TIMECUTTER_PORT="${TIMECUTTER_PORT}" \
  "${WEB_VENV_PYTHON}" -m web.microservicio_Timecutter.timecutter

start_service \
  "youtube" "${ROOT_DIR}" "${YOUTUBE_SERVICE_PORT}" 15 \
  env \
    SOURCE_RTSP_URL="${YOUTUBE_SOURCE_INPUT}" \
    YOUTUBE_RTMP_URL="${YOUTUBE_RTMP_URL}" \
    YOUTUBE_STREAM_KEY="${YOUTUBE_STREAM_KEY}" \
    YOUTUBE_AUTO_START="${YOUTUBE_AUTO_START}" \
    YOUTUBE_SERVICE_PORT="${YOUTUBE_SERVICE_PORT}" \
    YOUTUBE_SERVICE_URL="${YOUTUBE_SERVICE_URL}" \
    MEDIA_STREAM_PATH="${MEDIA_STREAM_PATH}" \
    MEDIA_WEBRTC_BASE_URL="${MEDIA_WEBRTC_BASE_URL}" \
    LIVE_BUFFER_CATEGORY="${LIVE_BUFFER_CATEGORY}" \
    ARBITRATION_BUFFER_CATEGORY="${ARBITRATION_BUFFER_CATEGORY}" \
    LIVE_BUFFER_WINDOW_SECONDS="${LIVE_BUFFER_WINDOW_SECONDS}" \
    LIVE_BUFFER_PUBLISH_PUBLIC_CLIP="${LIVE_BUFFER_PUBLISH_PUBLIC_CLIP}" \
    VISION_LIVE_MAX_PROCESS_FPS="${VISION_LIVE_MAX_PROCESS_FPS}" \
    PREVIEW_ENCODE_FPS="${PREVIEW_ENCODE_FPS}" \
    VISION_PYTHON_EXECUTABLE="${VISION_PYTHON_EXECUTABLE}" \
    VISION_ALLOW_GUI_IF_NEEDED="${VISION_ALLOW_GUI_IF_NEEDED}" \
    VISION_APPLY_LENS_CORRECTION="${VISION_APPLY_LENS_CORRECTION}" \
    VISION_SOURCE_ID="${VISION_SOURCE_ID}" \
    "${WEB_VENV_PYTHON}" -m web.microservicio_youtube.main

start_service \
  "upload" "${ROOT_DIR}" "${UPLOAD_PORT}" 15 \
  env UPLOAD_PORT="${UPLOAD_PORT}" \
  "${WEB_VENV_PYTHON}" -m web.microservicio_upload.upload

sanitize_reflex_build_dir
start_service \
  "web_reflex" "${ROOT_DIR}/web/Web" "${REFLEX_FRONTEND_PORT},${REFLEX_BACKEND_PORT}" 90 \
  env \
    PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}" \
    YOUTUBE_SERVICE_URL="${YOUTUBE_SERVICE_URL}" \
    TIMECUTTER_SERVICE_URL="${TIMECUTTER_SERVICE_URL}" \
    MQTT_PORT="${MQTT_PORT}" \
    MEDIA_STREAM_PATH="${MEDIA_STREAM_PATH}" \
    MEDIA_WEBRTC_BASE_URL="${MEDIA_WEBRTC_BASE_URL}" \
    LIVE_BUFFER_CATEGORY="${LIVE_BUFFER_CATEGORY}" \
    ARBITRATION_BUFFER_CATEGORY="${ARBITRATION_BUFFER_CATEGORY}" \
    WEB_STATUS_POLL_SECONDS="${WEB_STATUS_POLL_SECONDS}" \
    WEB_LIBRARY_DEBOUNCE_MS="${WEB_LIBRARY_DEBOUNCE_MS}" \
    REFLEX_HOT_RELOAD_EXCLUDE_PATHS="${REFLEX_HOT_RELOAD_EXCLUDE_PATHS}" \
    REFLEX_FRONTEND_PORT="${REFLEX_FRONTEND_PORT}" \
    REFLEX_BACKEND_PORT="${REFLEX_BACKEND_PORT}" \
    "${WEB_VENV_REFLEX}" run

cat > "${ENV_FILE}" <<EOF
export RUN_ALL_MODE="${MODE}"
export INPUT_VIDEO_PATH="${INPUT_VIDEO_PATH}"
export INPUT_TARGET_SEC="${INPUT_TARGET_SEC}"
export VISION_SOURCE_ID="${VISION_SOURCE_ID}"
export VISION_PYTHON_EXECUTABLE="${VISION_PYTHON_EXECUTABLE}"
export VISION_ALLOW_GUI_IF_NEEDED="${VISION_ALLOW_GUI_IF_NEEDED}"
export VISION_APPLY_LENS_CORRECTION="${VISION_APPLY_LENS_CORRECTION}"
export SOURCE_RTSP_URL="${SOURCE_RTSP_URL}"
export YOUTUBE_SOURCE_INPUT="${YOUTUBE_SOURCE_INPUT}"
export YOUTUBE_RTMP_URL="${YOUTUBE_RTMP_URL}"
export YOUTUBE_AUTO_START="${YOUTUBE_AUTO_START}"
export MEDIA_STREAM_PATH="${MEDIA_STREAM_PATH}"
export MEDIA_WEBRTC_BASE_URL="${MEDIA_WEBRTC_BASE_URL}"
export LIVE_BUFFER_CATEGORY="${LIVE_BUFFER_CATEGORY}"
export ARBITRATION_BUFFER_CATEGORY="${ARBITRATION_BUFFER_CATEGORY}"
export LIVE_BUFFER_WINDOW_SECONDS="${LIVE_BUFFER_WINDOW_SECONDS}"
export LIVE_BUFFER_PUBLISH_PUBLIC_CLIP="${LIVE_BUFFER_PUBLISH_PUBLIC_CLIP}"
export VISION_LIVE_MAX_PROCESS_FPS="${VISION_LIVE_MAX_PROCESS_FPS}"
export PREVIEW_ENCODE_FPS="${PREVIEW_ENCODE_FPS}"
export WEB_STATUS_POLL_SECONDS="${WEB_STATUS_POLL_SECONDS}"
export WEB_LIBRARY_DEBOUNCE_MS="${WEB_LIBRARY_DEBOUNCE_MS}"
export REFLEX_HOT_RELOAD_EXCLUDE_PATHS="${REFLEX_HOT_RELOAD_EXCLUDE_PATHS}"
export YOUTUBE_SERVICE_PORT="${YOUTUBE_SERVICE_PORT}"
export YOUTUBE_SERVICE_URL="${YOUTUBE_SERVICE_URL}"
export TIMECUTTER_PORT="${TIMECUTTER_PORT}"
export TIMECUTTER_SERVICE_URL="${TIMECUTTER_SERVICE_URL}"
export UPLOAD_PORT="${UPLOAD_PORT}"
export UPLOAD_SERVICE_URL="${UPLOAD_SERVICE_URL}"
export MQTT_PORT="${MQTT_PORT}"
export REFLEX_FRONTEND_PORT="${REFLEX_FRONTEND_PORT}"
export REFLEX_BACKEND_PORT="${REFLEX_BACKEND_PORT}"
EOF

cat <<EOF

Servicios lanzados.

URLs utiles:
  Web Reflex:        http://localhost:${REFLEX_FRONTEND_PORT}
  Timecutter:        ${TIMECUTTER_SERVICE_URL}
  YouTube relay:     ${YOUTUBE_SERVICE_URL}
  Upload:            ${UPLOAD_SERVICE_URL}
  MediaMTX WebRTC:   ${PREVIEW_STREAM_URL}

Modo:
  ${MODE}

Video de entrada:
  ${INPUT_VIDEO_PATH}

Segundo objetivo en vision:
  ${INPUT_TARGET_SEC}

Fuente para el relay y preview web:
  ${YOUTUBE_SOURCE_INPUT}

Logs:
  ${LOG_DIR}

Variables guardadas en:
  ${ENV_FILE}

Para detener todo:
  ./stop_all.sh
EOF
