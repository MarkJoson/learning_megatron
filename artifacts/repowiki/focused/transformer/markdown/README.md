# transformer

# Megatron-Core MoE

> 高性能 MoE 模型训练库，支持多种并行策略与优化技术。

Megatron-Core MoE 是 Megatron-LM 框架中专用于混合专家（Mixture of Experts）模型训练的核心模块。它提供了丰富的并行映射，将专家并行与数据、张量、序列和流水线并行结合，显著提升大规模 MoE 模型的训练效率。例如，在 Mixtral 8X7B bf16 训练中可实现 468 TFLOPS 的性能。

该模块包含完整的 MoE 层实现，涵盖路由器、负载均衡算法（如辅助损失和 Sinkhorn）、多种 token 分发机制（allgather、alltoall 等），以及性能优化特性，如 GroupedGEMM、FP8 训练支持和分布式优化器。此外，还提供了模型转换工具和 upcycling 支持，便于从稠密模型初始化 MoE 模型。

项目代码结构清晰，包含多个子模块，如 moe 目录下的专家实现、路由器、token 分发器等，以及自定义层、注意力机制和 Transformer 块等基础组件。用户可通过命令行参数灵活配置 MoE 相关的超参数，如专家数量、路由 top-k、负载均衡类型等。

## Tech Stack

- **Python** 3.10+ (language)
- **PyTorch** 2.x (framework)
- **NVIDIA Transformer Engine** latest (library)
- **CUDA** 12.x (runtime)

## Key Features

- 支持专家并行与数据/张量/序列/流水线并行组合
- 多种负载均衡算法（辅助损失、Sinkhorn）
- GroupedGEMM 性能优化（bf16）
- FP8 训练支持
- 多种 token 分发机制（allgather、alltoall、alltoall_seq）
- 模型 upcycling 与粒度 upcycling 支持

## Getting Started

1. 克隆 Megatron-LM 仓库并安装依赖：pip install -r requirements.txt
2. 安装 NVIDIA Transformer Engine 和 CUDA 工具包
3. 配置环境变量（如 CUDA_HOME）并运行测试验证安装

## Contents

- [Overview](index.md)
- [Architecture](architecture.md)
- **Modules**
  - [root](modules/root.md)
  - [moe](modules/moe.md)
  - [custom_layers](modules/custom_layers.md)
- [Reading Guide](reading-guide.md)
