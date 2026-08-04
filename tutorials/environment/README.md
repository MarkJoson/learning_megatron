# 可复现运行环境

六篇教程固定使用两个互相隔离的镜像，避免训练依赖和 TensorRT-LLM 依赖互相升级：

| 镜像 | 固定基础镜像 | 用途 |
|---|---|---|
| `learning-megatron:train-v0.10` | `nvcr.io/nvidia/pytorch:24.07-py3` | 数据、训练、并行、TE/FP8、Mamba、checkpoint、MCore inference、ModelOpt |
| `learning-megatron:export-v0.10` | `nvcr.io/nvidia/tritonserver:25.01-trtllm-python-py3` | TensorRT-LLM 0.17 engine build 与 runtime |

源码始终由只读约定的 workspace mount 提供，镜像中不复制另一份 Megatron-LM。两台机器因此
执行同一个 commit `7ee599a25ca15f042c1087176b73ebddb0566d02` 和同一份实验代码。

## 构建与锁定

```bash
./tutorials/environment/build_images.sh train
./tutorials/environment/build_images.sh export
python tutorials/environment/lock_images.py \
  --output tutorials/environment/images.lock.json
```

首次拉取的 NGC 层很大。构建完成后，`images.lock.json` 记录本机内容寻址的 image ID，
`images.super.lock.json` 记录本次 8 卡正式运行的远端 image ID；验收报告中同时记录 Python、
PyTorch、GPU、compute capability 和关键包版本。本机未构建 export image 时会如实记录
`not-built`，不能把远端 digest 冒充本机镜像。

## 本机运行

```bash
./tutorials/environment/run_local.sh \
  python tutorials/environment/preflight.py --stack train
```

wrapper 固定使用 `--gpus all --ipc=host --ulimit memlock=-1`，并把 workspace 挂载到
`/workspace`。GPU 路径检测不到 CUDA 时会直接失败，不做 CPU fallback。

## `super` 运行

```bash
./tutorials/environment/run_super.sh \
  torchrun --standalone --nproc-per-node=8 \
  tutorials/environment/preflight.py --stack train
```

脚本先核对源码 commit，再用 rsync 同步源码、教程和数据；`.env`、`.git`、`.codegraph`、虚拟
环境和运行目录不会发送到远端。远端默认目录可用 `MCORE_SUPER_ROOT` 覆盖。

## 可传入的非敏感控制变量

- `MCORE_TUTORIAL_IMAGE`：选择 train 或 export image。
- `MCORE_TUTORIAL_DATA_DIR`：选择数据目录。
- `MCORE_EVIDENCE_ROOT`：默认 `tutorials/runs`；最终通过后可设为 `tutorials/evidence`。
- `MCORE_RUN_ID`：为不可覆盖的 checkpoint/engine 目录指定运行 ID。

这几个变量由 wrapper 显式传入容器；API key 不在允许列表中，也不会随 `run_super.sh` 同步。
