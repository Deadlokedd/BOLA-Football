#!/usr/bin/env bash
# scripts/setup.sh — Create or refresh the canonical project environment.
#
# Usage:
#   bash vision/scripts/setup.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3.10}"
VENV_DIR="${VENV_DIR:-${PROJECT_ROOT}/.venv}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "No se ha encontrado ${PYTHON_BIN}." >&2
  echo "Instala Python 3.10 o exporta PYTHON_BIN con un interprete valido." >&2
  exit 1
fi

if [[ ! -d "${VENV_DIR}" ]]; then
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

# shellcheck disable=SC1090
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip setuptools wheel
python -m pip install -e "${PROJECT_ROOT}[web,vision,dev]"

echo ""
echo "Entorno listo en ${VENV_DIR}"
echo "Activalo con: source ${VENV_DIR}/bin/activate"
