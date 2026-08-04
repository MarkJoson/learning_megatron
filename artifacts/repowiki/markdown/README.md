# core

# Megatron-Core

> 开源 PyTorch 库，提供 GPU 优化的 Transformer 训练组件与系统级并行技术。

Megatron-Core 是一个基于 PyTorch 的开源库，专注于大规模 Transformer 模型的高效训练。它提供了一系列 GPU 优化的核心构建模块，如注意力机制、Transformer 层、归一化层和嵌入技术，并内置了激活重计算、分布式检查点等功能。这些组件以模块化 API 形式提供，开发者可以灵活组合以构建自定义模型。

该库重点支持多种高级并行策略，包括张量并行、序列并行、流水线并行、上下文并行和 MoE 专家并行，以在 NVIDIA GPU 集群上实现最佳训练速度和稳定性。它还包含数据集处理工具（如 Retro 检索增强数据流程）、分布式检查点实现、推理支持（包括 TensorRT-LLM 导出）以及混合专家（MoE）模型的优化。

Megatron-Core 可与 NVIDIA NeMo 平台集成，也可独立使用原生 PyTorch 训练循环。它兼容所有 NVIDIA Tensor Core GPU，并支持 Hopper 架构上的 FP8 加速。

## Tech Stack

- **Python** 3.10+ (language)
- **PyTorch** 2.x (framework)
- **C++** 11 (language)
- **pybind11** latest (library)
- **NVIDIA Transformer Engine** 1.3+ (library)
- **FAISS** latest (library)
- **TensorRT-LLM** latest (library)

## Key Features

- 模块化的 Transformer 构建块（注意力、层、归一化、嵌入）
- 多种并行策略：张量、序列、流水线、上下文、MoE 专家并行
- 分布式检查点与激活重计算
- 支持混合专家（MoE）模型，含路由与负载均衡算法
- Retro 检索增强数据预处理与模型支持
- 推理支持，包括 TensorRT-LLM 导出
- FP8 加速（Hopper 架构）

## Getting Started

1. 安装 PyTorch 和必要的依赖（见 requirements.txt）。
2. 克隆仓库并安装 Megatron-Core 包（例如 `pip install -e .`）。
3. 可选：编译 C++ 扩展（在 datasets 目录运行 `make` 生成 helpers_cpp 模块）。

## Contents

- [Overview](index.md)
- [Architecture](architecture.md)
- **Modules**
  - [inference](modules/inference.md)
  - [dist_checkpointing](modules/dist_checkpointing.md)
  - [root](modules/root.md)
  - [export](modules/export.md)
  - [distributed](modules/distributed.md)
  - [tensor_parallel](modules/tensor_parallel.md)
  - [fusions](modules/fusions.md)
  - [optimizer](modules/optimizer.md)
  - [ssm](modules/ssm.md)
  - [pipeline_parallel](modules/pipeline_parallel.md)
  - [extensions](modules/extensions.md)
  - [transformer](modules/transformer.md)
  - [datasets](modules/datasets.md)
  - [models](modules/models.md)
- [Reading Guide](reading-guide.md)
- [Dependencies](dependencies.md)
