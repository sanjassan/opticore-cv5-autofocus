#!/usr/bin/env bash
# Enable ONNX Runtime TensorRT EP on this machine (aarch64 + CUDA 13).
# Current pip onnxruntime-gpu 1.24.4 only ships CUDA EP (no libonnxruntime_providers_tensorrt.so).
#
# Option A — NVIDIA / Jetson prebuilt wheel (if your L4T/JetPack matches):
#   Download onnxruntime_gpu-*-linux_aarch64.whl with TensorRT from:
#   https://elinux.org/Jetson_Zoo#ONNX_Runtime
#   pip install onnxruntime_gpu-*.whl --force-reinstall
#
# Option B — ORT CUDA 13 nightly (use --force-reinstall if pip says "already satisfied"):
#   pip install coloredlogs flatbuffers numpy packaging protobuf sympy
#   pip install --pre --force-reinstall --index-url \
#     https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/ort-cuda-13-nightly/pypi/simple/ \
#     onnxruntime-gpu
#
# Option C — Build from source (1–2 hours):
#   git clone --recursive https://github.com/microsoft/onnxruntime
#   cd onnxruntime
#   ./build.sh --config Release --update --build --parallel --build_wheel \
#     --use_tensorrt --cuda_home /usr/local/cuda \
#     --cudnn_home "$CONDA_PREFIX" \
#     --tensorrt_home "$(python -c 'import os,glob,tensorrt; print(glob.glob(os.path.join(os.path.dirname(tensorrt.__file__).replace(\"tensorrt\",\"tensorrt_libs\")))[0])')"
#   pip install build/Linux/Release/dist/onnxruntime_gpu-*.whl --force-reinstall
#
# Verify:
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate rfdetrv41121
TRT_LIBS="$(python -c "import os,glob,tensorrt; d=os.path.dirname(tensorrt.__file__); print(glob.glob(d.replace('tensorrt','tensorrt_libs'))[0])")"
export LD_LIBRARY_PATH="${TRT_LIBS}:${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
python - <<'PY'
import onnxruntime as ort
prov = ort.get_available_providers()
print("Providers:", prov)
if "TensorrtExecutionProvider" in prov:
    print("OK: TensorRT EP available")
else:
    print("MISSING: TensorrtExecutionProvider — need wheel/build with TRT (see script header)")
PY
