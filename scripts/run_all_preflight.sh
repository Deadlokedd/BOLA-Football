#!/usr/bin/env bash

log_preflight() {
  local message="$1"
  echo "${message}"
  if [[ -n "${RUN_ALL_PREFLIGHT_LOG:-}" ]]; then
    printf '%s\n' "${message}" >> "${RUN_ALL_PREFLIGHT_LOG}"
  fi
}

resolve_vision_python_executable() {
  local root_dir="$1"
  local explicit="${VISION_PYTHON_EXECUTABLE:-}"
  local fallback="${root_dir}/vision/venv/bin/python"

  if [[ -n "${explicit}" ]] && [[ -x "${explicit}" ]]; then
    printf '%s' "${explicit}"
    return 0
  fi

  if [[ -n "${explicit}" ]] && [[ ! -x "${explicit}" ]]; then
    log_preflight "[warn] VISION_PYTHON_EXECUTABLE=${explicit} no es ejecutable. Se intentará usar ${fallback}."
  fi

  if [[ -x "${fallback}" ]]; then
    printf '%s' "${fallback}"
    return 0
  fi

  echo "No se encontró un runtime válido para visión. Exporta VISION_PYTHON_EXECUTABLE o crea ${fallback}." >&2
  return 1
}

python_version_string() {
  local python_executable="$1"
  "${python_executable}" - <<'PY'
import platform
print(platform.python_version())
PY
}

ensure_python_modules() {
  local runtime_name="$1"
  local python_executable="$2"
  shift 2

  local output
  local status=0
  output="$(
    PYTHON_EXECUTABLE="${python_executable}" RUNTIME_NAME="${runtime_name}" MODULES="$*" \
      "${python_executable}" - <<'PY'
import importlib.util
import os
import sys

runtime_name = os.environ["RUNTIME_NAME"]
modules = [module for module in os.environ["MODULES"].split() if module]
missing = [module for module in modules if importlib.util.find_spec(module) is None]

if missing:
    print(
        f"Faltan dependencias en el runtime {runtime_name}: {', '.join(missing)}",
        file=sys.stderr,
    )
    sys.exit(1)
PY
  )" || status=$?

  if [[ ${status} -ne 0 ]]; then
    [[ -n "${output}" ]] && echo "${output}" >&2
    return ${status}
  fi

  return 0
}

preflight_web_runtime() {
  local python_executable="$1"
  ensure_python_modules \
    "web" \
    "${python_executable}" \
    reflex fastapi httpx paho.mqtt watchdog uvicorn
}

preflight_vision_runtime() {
  local python_executable="$1"
  ensure_python_modules \
    "vision" \
    "${python_executable}" \
    torch mmpose mmcv PIL
}

log_selected_runtimes() {
  local web_python="$1"
  local vision_python="$2"
  log_preflight "[preflight] Web runtime: ${web_python} (Python $(python_version_string "${web_python}"))"
  log_preflight "[preflight] Vision runtime: ${vision_python} (Python $(python_version_string "${vision_python}"))"
}
