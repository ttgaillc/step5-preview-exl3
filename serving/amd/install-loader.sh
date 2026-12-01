#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
wheel=ttg_step5_vllm-0.1.0-2rocm-py3-none-any.whl
echo "3ff815434a9f46d257898e1335503a04f48ae711f913ab9c39b616c08dc4b012  $wheel" | sha256sum -c -
# The ROCm image supplies the GPU stack. Replace any older TTG build of version 0.1.0.
python3 -m pip install --no-deps --force-reinstall "$wheel"
