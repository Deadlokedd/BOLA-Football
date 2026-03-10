#!/usr/bin/env bash
# scripts/setup.sh — Setup the environment.
#
# Usage:
#   cd vision/
#   bash scripts/setup.sh         # Install standard/GPU PyTorch (CUDA 12.1)
#   bash scripts/setup.sh --cpu   # Install CPU-only PyTorch
set -euo pipefail

VENV_DIR=".venv"
CPU_MODE=false

if [[ "${1:-}" == "--cpu" ]]; then
    CPU_MODE=true
fi

# ---------------------------------------------------------------------------
# 1. Install Python 3.11
# ---------------------------------------------------------------------------
sudo add-apt-repository ppa:deadsnakes/ppa -y
sudo apt update
sudo apt install python3.11 python3.11-venv -y

# ---------------------------------------------------------------------------
# 2. Create virtual environment
# ---------------------------------------------------------------------------
rm -rf "$VENV_DIR"
python3.11 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

pip install --upgrade pip wheel

# ---------------------------------------------------------------------------
# 3. PyTorch + MMCV (GPU or CPU)
# ---------------------------------------------------------------------------
if [ "$CPU_MODE" = true ]; then
    pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cpu
    pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cpu/torch2.1.0/index.html
else
    pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
    pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1.0/index.html
fi

# ---------------------------------------------------------------------------
# 4. OpenMMLab ecosystem
# ---------------------------------------------------------------------------
pip install mmengine
pip install mmdet
pip install mmpose

# ---------------------------------------------------------------------------
# 5. Other dependencies
# ---------------------------------------------------------------------------
pip install "opencv-python<4.10"
pip install chumpy==0.70 --no-build-isolation

# ---------------------------------------------------------------------------
# 6. Install the project itself (editable)
# ---------------------------------------------------------------------------
pip install -e .

# ---------------------------------------------------------------------------
# 7. Post-install fixes
# ---------------------------------------------------------------------------
# numpy < 2 is required by compiled extensions (mmcv, chumpy, etc.)
pip install "numpy<2.0.0" --force-reinstall --no-deps

echo ""
echo "Setup complete. Activate the environment with:  source $VENV_DIR/bin/activate"
