# DeepEP for DeepInfer on BW1100

本仓库针对 BW1100 上的 DeepInfer 推理做了专门适配。MoE 的 Dispatch 和 Combine 通过 HIP IPC 在 GPU 间分发激活、合并专家结果，支持单机多卡 eager 推理。通信使用 BF16 激活，可配合 DeepInfer 的 FP8 专家权重。

## 编译

进入 BW1100 的 DeepInfer 容器，加载已安装的 DTK 和 Python 环境。

```bash
docker exec -it deepseekv41-1112 bash
source /root/wangxian/activate_direct_fp8.sh
export EP_SRC=/root/wangxian/DeepEP-daa712b
```

容器已有 `$EP_SRC/deepep_dtk/` 时，直接执行下方的编译命令。首次准备源码时，在本仓库的完整检出目录执行以下命令，将适配包单独放到运行目录。

```bash
mkdir -p "$EP_SRC"
set -o pipefail
git archive daa712b -- deepep_dtk | tar -xf - -C "$EP_SRC"
```

```bash
if [ ! -s "$EP_SRC/deepep_dtk/libdeepep_dtk_native.so" ]; then
  bash "$EP_SRC/deepep_dtk/build_native_ep.sh" || exit 1
fi
```

编译脚本通过 `hipcc` 生成 `$EP_SRC/deepep_dtk/libdeepep_dtk_native.so`。后续启动可以直接复用该文件。

## 在 DeepInfer 中使用

按 DeepInfer README 完成工具链配置。进入实际的 DeepInfer 仓库目录，在同一容器终端启用 `native` 后端。 [DeepInfer 启动说明](https://github.com/wangxshuai/deepseekv41_hcu#启动环境)

```bash
cd /root/wangxian/DeepInfer-next-fusions-20261202
export PYTHONPATH="$PWD:$EP_SRC${PYTHONPATH:+:$PYTHONPATH}"
export DEEPINFER_DTK_CUDA=1 DEEPINFER_DTK_EP_BACKEND=native
export NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
export DEEPINFER_PREFILL_ATTEMPT_INTERVAL=1 DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=1
export DEEPINFER_DEVICE_IDS=0,1,2,3,4,5,6,7
python deployment/dtk-fp8/tests/run_text_fp8_smoke.py --check-only &&
  python -u deployment/dtk-fp8/tests/run_text_fp8_smoke.py
```

按实际空闲卡修改 `DEEPINFER_DEVICE_IDS`。启动日志中的 `dtk-native-hip-ipc` 表示 DeepInfer 已选中该后端。各 rank 打印 `TEXT_SMOKE_PASS` 后，文本冒烟测试完成。

## 独立测试 Dispatch 和 Combine

在 DeepEP 仓库根目录执行。用两张空闲卡校验路由、专家对齐和合并结果，无需加载模型。

```bash
CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH="$EP_SRC${PYTHONPATH:+:$PYTHONPATH}" \
  python -m torch.distributed.run --standalone --nproc_per_node=2 \
  adaptation/test_native_ep.py --capacity 129 --hidden 130 --tokens 1,2,8,32,127,128,129
```
