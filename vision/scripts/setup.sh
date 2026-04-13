#!/usr/bin/env bash
# scripts/setup.sh — Setup the environment.
#
# Usage:
#   cd vision/
#   bash scripts/setup.sh         # Install standard/GPU PyTorch (CUDA 12.1)
set -euo pipefail

VENV_DIR="venv"

# ---------------------------------------------------------------------------
# 1. Install Python 3.10
# ---------------------------------------------------------------------------
sudo add-apt-repository ppa:deadsnakes/ppa -y
sudo apt update
sudo apt install python3.10 python3.10-venv -y

# ---------------------------------------------------------------------------
# 2. Create virtual environment
# ---------------------------------------------------------------------------
rm -rf "$VENV_DIR"
python3.10 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

pip install --upgrade pip wheel

# ---------------------------------------------------------------------------
# 3. PyTorch + MMCV (GPU or CPU)
# ---------------------------------------------------------------------------
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1.0/index.html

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
pip install "numpy<2.0.0" --force-reinstall --no-deps

echo ""
echo "Setup complete. Activate the environment with:  source $VENV_DIR/bin/activate"
