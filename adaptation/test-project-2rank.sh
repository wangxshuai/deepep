#!/bin/bash
set -o pipefail
source /root/wangxian/activate_direct_fp8.sh
export TRITON_HIP_CLANG_PATH=/opt/dtk/aillvm/bin/clang-18
export NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
export DEEPINFER_TEST_REPO=/root/wangxian/DeepInfer-fused-moe-gate-20261130
export PYTHONPATH="$DEEPINFER_TEST_REPO:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=3,4
cd /root/wangxian/DeepEP-source-adapt-20261130
python -m torch.distributed.run --standalone --nproc_per_node=2 adaptation/test_project_ep.py > adaptation/logs/project-ep-2rank.log 2>&1
