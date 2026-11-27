#!/bin/bash
# Create the virtual environment of the release at the repo root.
#
#   bash environment/setup.sh fcso      # .venv-fcso:    ShapeNet experiments + evaluation of all experiments
#   bash environment/setup.sh hunyuan   # .venv-hunyuan: Hunyuan3D-2.1 compliance experiments
#
# Requires Python 3.10 (python3.10 or python3) and a CUDA 11.8 compatible driver.
# The hunyuan environment also needs the system libraries libGL and GLib (Debian/Ubuntu: apt-get install libgl1 libglib2.0-0).
# Paper hardware: NVIDIA V100 32GB (ShapeNet) and A100 40GB (Hunyuan3D).
set -e
NAME=$1
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$ROOT/.venv-$NAME"
PYTHON=$(command -v python3.10 || command -v python3)
"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 10), "Python 3.10 is required"'

"$PYTHON" -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip

case "$NAME" in
  fcso)
    pip install torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118
    pip install "numpy<2" fvcore iopath
    pip install --no-index --no-deps pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu118_pyt200/download.html
    pip install -r "$ROOT/environment/fcso.txt"
    ;;
  hunyuan)
    pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu118
    pip install -r "$ROOT/environment/hunyuan.txt"
    # Hunyuan3D shape-generation code; the 2.1 weights are downloaded from Hugging Face at the first run.
    pip install --no-deps git+https://github.com/Tencent/Hunyuan3D-2.git@f8db630
    ;;
  *)
    echo "usage: bash environment/setup.sh fcso|hunyuan" && exit 1
    ;;
esac
echo "Done: source $VENV/bin/activate"
