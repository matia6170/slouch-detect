#!/usr/bin/env bash
# Creates .venv and installs everything. Safe to run again.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/pip ]; then
    # --without-pip also works on Ubuntu without the python3-venv package
    python3 -m venv --without-pip .venv
    curl -sSfL https://bootstrap.pypa.io/get-pip.py | .venv/bin/python -
fi
.venv/bin/pip install -r requirements.txt

# spinepose[gpu] installs the CPU and GPU builds of onnxruntime into the same folder, and
# the CPU build can win. Remove both, then put back only the GPU build.
version=$(.venv/bin/pip show onnxruntime-gpu | sed -n 's/^Version: //p')
.venv/bin/pip uninstall -y onnxruntime onnxruntime-gpu
.venv/bin/pip install --no-deps "onnxruntime-gpu==$version"
.venv/bin/python -c "
import onnxruntime as ort
ort.preload_dlls()
assert 'CUDAExecutionProvider' in ort.get_available_providers(), 'no CUDA support'
print('onnxruntime', ort.__version__, 'with CUDA')"
