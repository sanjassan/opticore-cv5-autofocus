#!/usr/bin/env bash
# 建立 CV5 .venv — GPU 套件沿用 conda rfdetrv41121 的 site-packages
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_PY="${CONDA_PY:-$HOME/anaconda3/envs/rfdetrv41121/bin/python}"
VENV="$ROOT/.venv"

if [ ! -x "$CONDA_PY" ]; then
  echo "找不到 conda Python: $CONDA_PY"
  echo "請設定 CONDA_PY 或先建立 rfdetrv41121 環境"
  exit 1
fi

"$CONDA_PY" -m venv "$VENV"
# shellcheck source=/dev/null
source "$VENV/bin/activate"
pip install -U pip wheel
pip install numpy opencv-python pillow pyserial

# 讓 venv 能 import conda 內的 onnxruntime-gpu / torch 等
CONDA_SITE="$("$CONDA_PY" -c "import site; print(site.getsitepackages()[0])")"
PTH="$VENV/lib/python$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')/site-packages/conda_gpu.pth"
echo "$CONDA_SITE" > "$PTH"

python -c "import onnxruntime; print('onnxruntime OK:', onnxruntime.__version__)"
python -c "import cv2; print('cv2 OK:', cv2.__version__)"
echo "venv ready: $VENV/bin/python"
echo "啟動: ./run_cv5.sh"
