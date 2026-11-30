#!/bin/bash
set -o pipefail
source /root/wangxian/activate_direct_fp8.sh
cd /root/wangxian/DeepEP-source-adapt-20261130
mkdir -p adaptation/logs
export MAX_JOBS=2
export EP_NCCL_ROOT_DIR="$CUDA_HOME/targets/x86_64-linux"
python setup.py build_ext --build-lib build/dtk-lib --build-temp build/dtk-temp > adaptation/logs/build-original.log 2>&1
