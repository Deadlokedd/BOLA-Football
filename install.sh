#!/usr/bin/env bash
# install.sh — Prepara los dos entornos Python necesarios desde cero.
#
# Entornos creados:
#   .venv/         Python 3.12  — web, microservicios y tests de integración
#   vision/venv/   Python 3.10  — worker de visión (MMPose exige exactamente 3.10)
#
# Uso:
#   bash install.sh
#
# Variables opcionales:
#   PYTHON_WEB    intérprete Python 3.12 (por defecto: python3.12)
#   PYTHON_VISION intérprete Python 3.10 (por defecto: python3.10)

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_WEB="${PYTHON_WEB:-python3.12}"
PYTHON_VISION="${PYTHON_VISION:-python3.10}"

for BIN in "${PYTHON_WEB}" "${PYTHON_VISION}"; do
  if ! command -v "${BIN}" >/dev/null 2>&1; then
    echo "ERROR: no se encontró '${BIN}'." >&2
    echo "Instálalo o exporta PYTHON_WEB / PYTHON_VISION con rutas válidas." >&2
    exit 1
  fi
done

# ── Entorno web (.venv, Python 3.12) ─────────────────────────────────────────
echo "==> [1/2] Entorno web  (.venv, $(${PYTHON_WEB} --version 2>&1))"
"${PYTHON_WEB}" -m venv "${ROOT}/.venv"
"${ROOT}/.venv/bin/pip" install --quiet --upgrade pip setuptools wheel
"${ROOT}/.venv/bin/pip" install --quiet -e "${ROOT}[web,dev]"

# ── Entorno visión (vision/venv, Python 3.10) ─────────────────────────────────
echo "==> [2/2] Entorno visión  (vision/venv, $(${PYTHON_VISION} --version 2>&1))"
"${PYTHON_VISION}" -m venv "${ROOT}/vision/venv"
"${ROOT}/vision/venv/bin/pip" install --quiet --upgrade pip setuptools wheel
"${ROOT}/vision/venv/bin/pip" install --quiet -e "${ROOT}[vision,dev]"

echo ""
echo "Instalación completada."
echo ""
echo "  Activar entorno web:    source .venv/bin/activate"
echo "  Activar entorno visión: source vision/venv/bin/activate"
echo ""
echo "  Arrancar el sistema:    ./run_all.sh"
